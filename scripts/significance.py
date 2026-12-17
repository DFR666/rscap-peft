"""Paired bootstrap significance tests on per-image CIDEr (E7/statistics).

For every system: bootstrap 95% CI of mean CIDEr (resampling test images,
2000 draws).  For every system pair: paired bootstrap difference, 95% CI and
two-sided p-value.  If a system is given several prediction files (e.g. three
seeds), its per-image score is the mean over those files.

Usage:
  python scripts/significance.py --data ucm \
    --sys zero=outputs/eval_ucm_test_base.json \
    --sys full=outputs/eval_ucm_full_s42_test.json,outputs/eval_ucm_full_s1024_test.json,outputs/eval_ucm_full_s2026_test.json ...
"""
import argparse
import json
import os
import sys

import numpy as np
from pycocoevalcap.cider.cider_scorer import CiderScorer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from metrics.ref_metrics import tokenize_caption  # noqa: E402


def per_image_cider(recs, preds):
    sc = CiderScorer()
    for r in recs:
        k = r["image_id"]
        sc.cook_append(tokenize_caption(preds[k]), [tokenize_caption(c) for c in r["captions"]])
    _, per = sc.compute_score()
    return np.asarray(per, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sys", action="append", required=True, help="name=path[,path2,...]")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    recs = json.load(open(os.path.join(ROOT, "data", "processed", args.data, "test.json"), encoding="utf-8"))
    n = len(recs)
    names, cols = [], []
    for spec in args.sys:
        name, paths = spec.split("=", 1)
        vecs = []
        for p in paths.split(","):
            p = p.strip()
            if not os.path.exists(p):
                print("skip missing", p)
                continue
            preds = json.load(open(p, encoding="utf-8"))["predictions"]
            vecs.append(per_image_cider(recs, preds))
        if not vecs:
            continue
        names.append(name)
        cols.append(np.mean(vecs, axis=0))

    S = np.stack(cols, axis=1)  # (N, K)
    K = S.shape[1]
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, size=(args.boot, n))
    boot = S[idx].mean(axis=1)  # (B, K)

    out = {"data": args.data, "n": n, "boot": args.boot, "systems": {}, "pairs": []}
    print("\n== %s: mean CIDEr with bootstrap 95%% CI (n=%d, B=%d) ==" % (args.data, n, args.boot))
    for k, name in enumerate(names):
        lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
        out["systems"][name] = {"mean": round(float(S[:, k].mean()), 4),
                                "ci95": [round(float(lo), 4), round(float(hi), 4)]}
        print("%-26s mean=%.4f  CI95=[%.4f, %.4f]" % (name, S[:, k].mean(), lo, hi))

    print("\n== paired bootstrap differences (A - B) ==")
    print("%-26s %-26s %8s %-20s %8s" % ("A", "B", "diff", "CI95", "p"))
    for a in range(K):
        for b in range(a + 1, K):
            d = boot[:, a] - boot[:, b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (args.boot + 1)
            p = min(1.0, float(p))
            out["pairs"].append({"a": names[a], "b": names[b],
                                 "diff": round(float(S[:, a].mean() - S[:, b].mean()), 4),
                                 "ci95": [round(float(lo), 4), round(float(hi), 4)],
                                 "p": round(p, 5)})
            print("%-26s %-26s %+8.4f [%+.4f, %+.4f]  %.5f"
                  % (names[a], names[b], S[:, a].mean() - S[:, b].mean(), lo, hi, p))

    outp = os.path.join(ROOT, "outputs", "significance_%s.json" % args.data)
    json.dump(out, open(outp, "w", encoding="utf-8"), indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
