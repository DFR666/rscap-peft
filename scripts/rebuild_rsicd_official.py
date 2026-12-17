"""Rebuild RSICD split jsons from the official dataset_rsicd.json annotation.

Images stay in data/processed/rsicd/images (all 10921 official files are present).
The previous jsons were derived from a HF parquet mirror whose captions only match
the official annotation for 57-73% of entries, so they are archived to parquet_v1/.
"""
import hashlib
import json
import os
import shutil
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "processed", "rsicd")
IMG_DIR = os.path.join(OUT, "images")
RAW = os.path.join(ROOT, "data", "rsicd_repo", "dataset_rsicd.json")


def main():
    raw = json.load(open(RAW, encoding="utf-8"))
    images = raw["images"]
    have = set(os.listdir(IMG_DIR))

    by_split = {"train": [], "val": [], "test": []}
    for item in images:
        split = item["split"]
        name = os.path.basename(item["filename"])
        if name not in have:
            raise FileNotFoundError(name)
        caps = [s["raw"].strip() for s in item["sentences"]]
        by_split[split].append({"image_id": "rsicd_%s_%05d" % (split, len(by_split[split])), "filename": name, "captions": caps})

    backup = os.path.join(OUT, "parquet_v1")
    os.makedirs(backup, exist_ok=True)
    for sp in ["train", "val", "test"]:
        old = os.path.join(OUT, "%s.json" % sp)
        if os.path.exists(old) and not os.path.exists(os.path.join(backup, "%s.json" % sp)):
            shutil.move(old, os.path.join(backup, "%s.json" % sp))

    for sp, recs in by_split.items():
        json.dump(recs, open(os.path.join(OUT, "%s.json" % sp), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    md5s = {}
    for sp, recs in by_split.items():
        hs = []
        for r in recs:
            with open(os.path.join(IMG_DIR, r["filename"]), "rb") as f:
                hs.append(hashlib.md5(f.read()).hexdigest())
        md5s[sp] = hs
    flat = [m for ms in md5s.values() for m in ms]
    dup = {k: v for k, v in Counter(flat).items() if v > 1}
    leak = {}
    keys = ["train", "val", "test"]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            leak["%s-%s" % (a, b)] = len(set(md5s[a]) & set(md5s[b]))
    report = {
        "dataset": "rsicd",
        "source": "official dataset_rsicd.json (Lu et al. 2017)",
        "splits": {s: {"images": len(r), "unique_md5": len(set(md5s[s]))} for s, r in by_split.items()},
        "duplicate_md5_count": len(dup),
        "cross_split_md5_overlap": leak,
    }
    json.dump(report, open(os.path.join(OUT, "dedup_report.json"), "w", encoding="utf-8"), indent=1)

    for sp, recs in by_split.items():
        caps = [c for r in recs for c in r["captions"]]
        print(sp, "images", len(recs), "captions", len(caps), "unique", len(set(c.lower() for c in caps)))
    print("dedup:", report["duplicate_md5_count"], "leak:", leak)


if __name__ == "__main__":
    main()
