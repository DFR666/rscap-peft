"""Convert HF parquet mirrors (RSICD, UCM) into extracted images and per-split json records.

Also computes md5 checks for duplicates and cross-split leakage.
"""
import hashlib
import io
import json
import os
import sys
from collections import Counter

import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "processed")


def save_split(df, kind, split, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    records = []
    md5s = []
    for idx, row in df.iterrows():
        img = row["image"]
        raw = img["bytes"] if isinstance(img, dict) else img
        if kind == "rsicd":
            name = os.path.basename(row["filename"])
            caps = [str(c).strip() for c in list(row["captions"])]
        else:
            name = os.path.basename(row["file_name"])
            caps = [str(row["caption_%d" % k]).strip() for k in range(1, 6)]
        path = os.path.join(out_dir, name)
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(raw)
        md5s.append(hashlib.md5(raw).hexdigest())
        records.append({"image_id": "%s_%s_%05d" % (kind, split, idx), "filename": name, "captions": caps})
    return records, md5s


def prepare_sydney():
    import zipfile

    zpath = os.path.join(ROOT, "data", "hf", "sydney", "Sydney_captions.zip")
    z = zipfile.ZipFile(zpath)
    data = json.loads(z.read("dataset.json"))
    out_dir = os.path.join(OUT, "sydney", "images")
    out_json = os.path.join(OUT, "sydney")
    os.makedirs(out_dir, exist_ok=True)
    by_split = {"train": [], "val": [], "test": []}
    md5s = {"train": [], "val": [], "test": []}
    for item in data["images"]:
        split = item["split"]
        name = os.path.basename(item["filename"])
        raw = z.read("images/" + name)
        path = os.path.join(out_dir, name)
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(raw)
        md5s[split].append(hashlib.md5(raw).hexdigest())
        by_split[split].append(
            {
                "image_id": "sydney_%s_%05d" % (split, item["imgid"]),
                "filename": name,
                "captions": [s["raw"].strip() for s in item["sentences"]],
            }
        )
    for split, records in by_split.items():
        json.dump(records, open(os.path.join(out_json, "%s.json" % split), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    flat = [m for ms in md5s.values() for m in ms]
    dup = {k: v for k, v in Counter(flat).items() if v > 1}
    leak = {}
    keys = list(md5s)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            leak["%s-%s" % (a, b)] = len(set(md5s[a]) & set(md5s[b]))
    report = {
        "dataset": "sydney",
        "splits": {s: {"images": len(r), "unique_md5": len(set(md5s[s]))} for s, r in by_split.items()},
        "duplicate_md5_count": len(dup),
        "cross_split_overlap": leak,
    }
    json.dump(report, open(os.path.join(out_json, "dedup_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


def main(kind):
    if kind == "sydney":
        return prepare_sydney()
    if kind == "rsicd":
        src = os.path.join(ROOT, "data", "hf", "rsicd", "data")
        splits = {"train": "train", "val": "valid", "test": "test"}
    else:
        src = os.path.join(ROOT, "data", "hf", "ucm", "data")
        splits = {"train": "train", "val": "validation", "test": "test"}

    out_dir = os.path.join(OUT, kind, "images")
    out_json = os.path.join(OUT, kind)
    os.makedirs(out_json, exist_ok=True)
    all_md5 = {}
    summary = {}
    for split, fname in splits.items():
        df = pd.read_parquet(os.path.join(src, "%s-00000-of-00001.parquet" % fname))
        records, md5s = save_split(df, kind, split, out_dir)
        json.dump(records, open(os.path.join(out_json, "%s.json" % split), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        all_md5[split] = md5s
        ncap = Counter(len(r["captions"]) for r in records)
        summary[split] = {"images": len(records), "captions_per_image": dict(ncap), "unique_md5": len(set(md5s))}

    flat = [m for ms in all_md5.values() for m in ms]
    dup = {k: v for k, v in Counter(flat).items() if v > 1}
    leak = {}
    for a in all_md5:
        for b in all_md5:
            if a < b:
                leak["%s-%s" % (a, b)] = len(set(all_md5[a]) & set(all_md5[b]))
    report = {"dataset": kind, "splits": summary, "duplicate_md5_count": len(dup), "cross_split_overlap": leak}
    json.dump(report, open(os.path.join(out_json, "dedup_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rsicd")
