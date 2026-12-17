"""Pick qualitative examples for E8 (per dataset) and write
../output/paper/CASES.md:
  - LoRA win: full-FT CIDEr low but LoRA A+B+C+D relatively high
  - LoRA loss: full-FT high but LoRA low
  - repetitive baseline (linear / LoRA A+B with high repeated-bigram share)
  - zero-shot generic caption
"""
import json
import os
import sys
from collections import Counter

from pycocoevalcap.cider.cider_scorer import CiderScorer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from metrics.ref_metrics import tokenize_caption  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
PAPER = os.path.join(os.path.dirname(ROOT), "output", "paper")
SYSTEMS = {
    "ucm": {
        "zero-shot": "eval_ucm_test_base.json",
        "linear": "eval_ucm_linear_s42_test.json",
        "LoRA A+B": "eval_ucm_lora_AB_s42_test.json",
        "LoRA A+B+C+D": "eval_ucm_lora_ABCD_lr1e-3_test.json",
        "full FT": "eval_ucm_full_s42_test.json",
    },
    "sydney": {
        "zero-shot": "eval_sydney_test_base.json",
        "linear": "eval_sydney_linear_s42_test.json",
        "LoRA A+B": "eval_sydney_lora_AB_s42_test.json",
        "LoRA A+B+C+D": "eval_sydney_lora_ABCD_s42_test.json",
        "full FT": "eval_sydney_full_s42_test.json",
    },
    "rsicd": {
        "zero-shot": "eval_rsicd_test_base.json",
        "linear": "eval_rsicd_linear_s42_test.json",
        "LoRA A+B": "eval_rsicd_lora_AB_s42_test.json",
        "LoRA A+B+C+D": "eval_rsicd_lora_ABCD_s42_test.json",
        "full FT": "eval_rsicd_full_s42_test.json",
    },
}


def per_image(recs, preds):
    sc = CiderScorer()
    for r in recs:
        sc.cook_append(tokenize_caption(preds[r["image_id"]]), [tokenize_caption(c) for c in r["captions"]])
    _, per = sc.compute_score()
    return per


def rep2(text):
    toks = tokenize_caption(text).lower().split()
    if len(toks) < 3:
        return 0.0
    g = [tuple(toks[i:i + 2]) for i in range(len(toks) - 1)]
    c = Counter(g)
    return sum(v - 1 for v in c.values() if v > 1) / len(g)


def main():
    lines = ["# Qualitative examples (E8)\n",
             "Each block lists the image id, two reference captions, predictions of the systems and per-image CIDEr (same scorer as the main evaluation).\n"]
    for ds in ["ucm", "sydney", "rsicd"]:
        recs = json.load(open(os.path.join(ROOT, "data", "processed", ds, "test.json"), encoding="utf-8"))
        preds = {k: json.load(open(os.path.join(OUT, fn), encoding="utf-8"))["predictions"] for k, fn in SYSTEMS[ds].items()}
        cider = {k: per_image(recs, p) for k, p in preds.items()}
        ids = [r["image_id"] for r in recs]
        refs = {r["image_id"]: r["captions"] for r in recs}

        def c(k, iid):
            return cider[k][ids.index(iid)]

        # candidates
        win = max(ids, key=lambda i: c("LoRA A+B+C+D", i) - c("full FT", i))
        loss = max(ids, key=lambda i: c("full FT", i) - c("LoRA A+B+C+D", i))
        rep_lin = max(ids, key=lambda i: rep2(preds["linear"][i]) if "linear" in preds else 0)
        rep_ab = max(ids, key=lambda i: rep2(preds["LoRA A+B"][i]))
        low_full = min(ids, key=lambda i: c("full FT", i))
        picks = [
            ("LoRA win (largest LoRA − full gap)", win),
            ("LoRA loss (largest full − LoRA gap)", loss),
            ("Repetitive output: linear probe", rep_lin),
            ("Repetitive output: LoRA A+B", rep_ab),
            ("Lowest full-FT score", low_full),
        ]
        lines.append("\n## %s\n" % ds.upper())
        for title, iid in picks:
            lines.append("### %s — `%s`\n" % (title, iid))
            lines.append("- **Ref 1:** %s" % refs[iid][0])
            lines.append("- **Ref 2:** %s" % refs[iid][1])
            for k in SYSTEMS[ds]:
                lines.append("- **%s** (CIDEr %.2f): %s" % (k, c(k, iid), preds[k][iid]))
            lines.append("")
    os.makedirs(PAPER, exist_ok=True)
    out = os.path.join(PAPER, "CASES.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
