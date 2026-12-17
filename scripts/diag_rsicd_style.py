"""Inspect caption style across RSICD splits and per-image CIDEr distribution."""
import json
import random
import statistics
import sys
from collections import Counter

sys.path.insert(0, "src")
from metrics.ref_metrics import score_captions, tokenize_caption


def main():
    splits = {}
    for sp in ["train", "val", "test"]:
        splits[sp] = json.load(open("data/processed/rsicd/%s.json" % sp, encoding="utf-8"))
    random.seed(0)
    for sp in ["train", "val", "test"]:
        recs = splits[sp]
        print("=====", sp, len(recs), "images")
        for r in random.sample(recs, 3):
            print(" ", r["filename"])
            for c in r["captions"][:3]:
                print("    -", c[:110])
    # length / vocabulary stats
    for sp in ["train", "val", "test"]:
        caps = [c for r in splits[sp] for c in r["captions"]]
        toks = [tokenize_caption(c).split() for c in caps]
        lens = [len(t) for t in toks]
        print(sp, "mean len", round(statistics.mean(lens), 2), "median", statistics.median(lens),
              "p90", sorted(lens)[int(0.9 * len(lens))], "vocab", len(set(w for t in toks for w in t)))
        # duplicate captions within split and repeated captions per image
        c = Counter(c.strip().lower() for c in caps)
        print("   most common captions:", [(k[:50], v) for k, v in c.most_common(3)])
        dup_in_img = sum(1 for r in splits[sp] if len(set(c.strip().lower() for c in r["captions"])) < 5)
        print("   images with duplicate captions:", dup_in_img, "/", len(splits[sp]))

    # per-image CIDEr on test
    te = splits["test"]
    refs = {r["image_id"]: r["captions"] for r in te}
    preds = json.load(open("outputs/eval_rsicd_full_s42_test.json", encoding="utf-8"))["predictions"]
    per = []
    for r in te:
        k = r["image_id"]
        s = score_captions({k: [preds[k]]}, {k: refs[k]}, with_java_metrics=False)
        per.append(s["CIDEr"])
    per_sorted = sorted(per)
    print("per-image CIDEr: mean %.3f median %.3f p10 %.3f p90 %.3f zero-count %d" % (
        statistics.mean(per), statistics.median(per), per_sorted[int(0.1 * len(per))], per_sorted[int(0.9 * len(per))],
        sum(1 for x in per if x < 0.01)))


if __name__ == "__main__":
    main()
