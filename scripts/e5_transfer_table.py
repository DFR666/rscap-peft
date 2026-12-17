"""E5 cross-dataset zero-shot transfer summary.

Reads outputs/eval_xfer_*.json produced at the end of run_queue4.sh
(naming: xfer_<src>_<lora|full>_to_<tgt>) plus the target zero-shot baselines
and the in-domain source scores, and prints a transfer table.
Writes outputs/e5_transfer.json.
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

IN_DOMAIN = {
    "ucm_full": "eval_ucm_full_s42_test.json",
    "sydney_full": "eval_sydney_full_s42_test.json",
    "rsicd_full": "eval_rsicd_full_s42_test.json",
    "ucm_lora": "eval_ucm_lora_ABCD_lr1e-3_test.json",
    "sydney_lora": "eval_sydney_lora_ABCD_s42_test.json",
    "rsicd_lora": "eval_rsicd_lora_ABCD_s42_test.json",
}


def sc(path):
    d = json.load(open(path, encoding="utf-8"))["scores"]
    return {k: round(float(d[k]), 4) for k in ["Bleu_4", "ROUGE_L", "CIDEr"]}


def main():
    base = {}
    for tgt in ["ucm", "sydney", "rsicd"]:
        p = os.path.join(OUT, "eval_%s_test_base.json" % tgt)
        if os.path.exists(p):
            base[tgt] = sc(p)
    ind = {}
    for k, fn in IN_DOMAIN.items():
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            ind[k] = sc(p)

    rows = []
    print("| transfer | kind | BLEU-4 | ROUGE-L | CIDEr | zero-shot target | in-domain source |")
    print("|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(OUT, "eval_xfer_*.json"))):
        name = os.path.basename(f)[5:-5]
        m = re.match(r"xfer_(\w+?)_(lora|full)_to_(\w+)$", name)
        if not m:
            continue
        src, kind, tgt = m.group(1), m.group(2), m.group(3)
        s = sc(f)
        zb = base.get(tgt, {}).get("CIDEr")
        src_in = ind.get("%s_%s" % (src, kind), {}).get("CIDEr")
        rows.append({"src": src, "kind": kind, "tgt": tgt, **s, "zero_target": zb, "in_domain": src_in})
        print("| %s -> %s | %s | %.4f | %.4f | %.4f | %s | %s |" % (
            src, tgt, kind, s["Bleu_4"], s["ROUGE_L"], s["CIDEr"],
            ("%.4f" % zb) if zb is not None else "-", ("%.4f" % src_in) if src_in is not None else "-"))

    json.dump({"rows": rows}, open(os.path.join(OUT, "e5_transfer.json"), "w"), indent=2)
    print("\nsaved outputs/e5_transfer.json (%d rows)" % len(rows))


if __name__ == "__main__":
    main()
