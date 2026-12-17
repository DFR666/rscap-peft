"""E6 system-level meta analysis: for each dataset, correlate reference-free
scores (CLIPScore, MRR) with test CIDEr over the full pool of evaluated
systems (all seeds / ablations available in outputs/reffree/).

Writes outputs/e6_system_meta.json and prints the per-dataset ranking
correlations plus the systems with the largest disagreement.
"""
import glob
import json
import os

from scipy.stats import kendalltau, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
RR = os.path.join(OUT, "reffree")


def eval_path(name):
    p = os.path.join(OUT, "eval_%s_test.json" % name)
    if os.path.exists(p):
        return p
    if name.endswith("_test_base"):
        p = os.path.join(OUT, "eval_%s.json" % name)
        if os.path.exists(p):
            return p
    return None


def main():
    res = {}
    for ds in ["ucm", "sydney", "rsicd"]:
        rows = []
        for f in sorted(glob.glob(os.path.join(RR, "%s_*.json" % ds))):
            r = json.load(open(f, encoding="utf-8"))
            name = r["name"]
            ep = eval_path(name)
            if ep is None:
                continue
            s = json.load(open(ep, encoding="utf-8"))["scores"]
            rows.append({"name": name, "cider": s["CIDEr"], "clip": r["clipscore"], "mrr": r["mrr"], "r1": r["r@1"]})
        if len(rows) < 3:
            continue
        cider = [r["cider"] for r in rows]
        clip = [r["clip"] for r in rows]
        mrr = [r["mrr"] for r in rows]
        sp_c = spearmanr(clip, cider)
        sp_m = spearmanr(mrr, cider)
        kt_c = kendalltau(clip, cider)
        kt_m = kendalltau(mrr, cider)
        res[ds] = {
            "n_systems": len(rows),
            "clip_vs_cider": {"spearman": round(float(sp_c.statistic), 4), "p": float(sp_c.pvalue)},
            "mrr_vs_cider": {"spearman": round(float(sp_m.statistic), 4), "p": float(sp_m.pvalue)},
            "clip_kendall": {"tau": round(float(kt_c.statistic), 4), "p": float(kt_c.pvalue)},
            "mrr_kendall": {"tau": round(float(kt_m.statistic), 4), "p": float(kt_m.pvalue)},
            "rows": rows,
        }
        # largest disagreements: rank by cider vs rank by clip
        order_c = {r["name"]: i for i, r in enumerate(sorted(rows, key=lambda r: -r["cider"]))}
        order_k = {r["name"]: i for i, r in enumerate(sorted(rows, key=lambda r: -r["clip"]))}
        for r in rows:
            r["rank_cider"] = order_c[r["name"]] + 1
            r["rank_clip"] = order_k[r["name"]] + 1
            r["rank_gap"] = r["rank_clip"] - r["rank_cider"]
        worst = sorted(rows, key=lambda r: -abs(r["rank_gap"]))[:3]
        print("\n== %s: %d systems ==" % (ds, len(rows)))
        print("CLIPScore vs CIDEr: spearman %.3f (p=%.2g), kendall tau %.3f (p=%.2g)"
              % (sp_c.statistic, sp_c.pvalue, kt_c.statistic, kt_c.pvalue))
        print("MRR       vs CIDEr: spearman %.3f (p=%.2g), kendall tau %.3f (p=%.2g)"
              % (sp_m.statistic, sp_m.pvalue, kt_m.statistic, kt_m.pvalue))
        print("largest rank disagreements (name, CIDEr rank, CLIP rank, CIDEr, CLIPScore):")
        for r in worst:
            print("  %-34s #%2d vs #%2d  cider=%.3f clip=%.4f" % (r["name"], r["rank_cider"], r["rank_clip"], r["cider"], r["clip"]))

    json.dump(res, open(os.path.join(OUT, "e6_system_meta.json"), "w"), indent=2)
    print("\nsaved outputs/e6_system_meta.json")


if __name__ == "__main__":
    main()
