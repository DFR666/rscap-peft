"""E4 few-shot summary: UCM subset ratio {1,5,10,25,50}% x {LoRA, full, linear}
x 3 seeds, test CIDEr mean +/- sd.  Writes outputs/e4_fewshot.json and
outputs/figures/fig_e4_fewshot.png.
"""
import collections
import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
RUNS = os.path.join(OUT, "runs")

PCTS = [1, 5, 10, 25, 50]
MODES = ["lora", "full", "linear"]


def run_name(mode, pct, seed):
    return "ucm_%s_fs%d_s%d" % ("lora_ABCD" if mode == "lora" else mode, pct, seed)


def main():
    res = {}
    print("| ratio | n_train | LoRA CIDEr | full CIDEr | linear CIDEr | LoRA-full |")
    print("|---|---|---|---|---|---|")
    for pct in PCTS:
        res[str(pct)] = {}
        n_train = max(1, int(round(1680 * pct / 100.0)))
        row = {}
        for mode in MODES:
            vals, b4, rl, vals_val = [], [], [], []
            for seed in [42, 1024, 2026]:
                d = os.path.join(RUNS, run_name(mode, pct, seed))
                log = os.path.join(d, "train_log.jsonl")
                ev = os.path.join(OUT, "eval_%s_test.json" % run_name(mode, pct, seed))
                if not (os.path.exists(log) and os.path.exists(ev)):
                    continue
                rows = [json.loads(x) for x in open(log) if x.strip()]
                if len(rows) < 15:
                    continue
                s = json.load(open(ev, encoding="utf-8"))["scores"]
                vals.append(s["CIDEr"])
                b4.append(s["Bleu_4"])
                rl.append(s["ROUGE_L"])
                vals_val.append(max(r["val_CIDEr"] for r in rows))
            if not vals:
                continue
            row[mode] = {
                "n": len(vals), "cider": round(st.mean(vals), 4),
                "sd": round(st.stdev(vals) if len(vals) > 1 else 0.0, 4),
                "bleu4": round(st.mean(b4), 4), "rougeL": round(st.mean(rl), 4),
                "val_best": round(st.mean(vals_val), 4),
                "seeds": [round(v, 4) for v in vals],
            }
        res[str(pct)] = row
        l = row.get("lora", {})
        f = row.get("full", {})
        li = row.get("linear", {})
        print("| %d%% | %d | %.4f±%.4f | %.4f±%.4f | %.4f±%.4f | %+.4f |" % (
            pct, n_train, l.get("cider", float("nan")), l.get("sd", 0), f.get("cider", float("nan")),
            f.get("sd", 0), li.get("cider", float("nan")), li.get("sd", 0),
            l.get("cider", 0) - f.get("cider", 0)))

    json.dump(res, open(os.path.join(OUT, "e4_fewshot.json"), "w"), indent=2)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    colors = {"lora": "#dd6b20", "full": "#2b6cb0", "linear": "#718096"}
    labels = {"lora": "LoRA ABCD (r16, lr 1e-3)", "full": "Full FT", "linear": "Linear probe"}
    x = PCTS
    for mode in MODES:
        m = [res[str(p)][mode]["cider"] for p in PCTS]
        s = [res[str(p)][mode]["sd"] for p in PCTS]
        ax.plot(x, m, marker="o", label=labels[mode], color=colors[mode])
        ax.fill_between(x, np.array(m) - np.array(s), np.array(m) + np.array(s), color=colors[mode], alpha=0.15)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(p) for p in PCTS])
    ax.set_xlabel("Training subset ratio (%)")
    ax.set_ylabel("Test CIDEr (UCM)")
    ax.set_title("Few-shot on UCM (3 seeds, mean +/- sd)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(OUT, "figures", "fig_e4_fewshot.png"))
    plt.close(fig)
    print("saved outputs/e4_fewshot.json and figures/fig_e4_fewshot.png")


if __name__ == "__main__":
    main()
