"""Per-image CIDEr diagnostics for the RSICD test predictions."""
import json
import sys

import numpy as np
from pycocoevalcap.cider.cider_scorer import CiderScorer

sys.path.insert(0, "src")
from metrics.ref_metrics import tokenize_caption


def main():
    te = json.load(open("data/processed/rsicd/test.json", encoding="utf-8"))
    preds = json.load(open("outputs/eval_rsicd_full_s42_test.json", encoding="utf-8"))["predictions"]
    scorer = CiderScorer()
    for r in te:
        k = r["image_id"]
        refs = [tokenize_caption(c) for c in r["captions"]]
        hyp = tokenize_caption(preds[k])
        scorer.cook_append(hyp, refs)
    mean, per = scorer.compute_score()
    per = np.array(per)
    print("mean %.4f median %.4f p10 %.4f p90 %.4f max %.4f" % (
        per.mean(), np.median(per), np.percentile(per, 10), np.percentile(per, 90), per.max()))
    print("count <0.1:", int((per < 0.1).sum()), "<0.5:", int((per < 0.5).sum()), ">2:", int((per > 2).sum()))
    order = np.argsort(per)
    print("--- lowest 5 ---")
    for i in order[:5]:
        r = te[i]
        print(r["image_id"], r["filename"], "CIDEr %.3f" % per[i])
        print("   PRED:", preds[r["image_id"]])
        print("   REF0:", r["captions"][0][:120])
    print("--- highest 5 ---")
    for i in order[-5:]:
        r = te[i]
        print(r["image_id"], r["filename"], "CIDEr %.3f" % per[i])
        print("   PRED:", preds[r["image_id"]])
        print("   REF0:", r["captions"][0][:120])


if __name__ == "__main__":
    main()
