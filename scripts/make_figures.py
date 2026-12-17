"""Paper figures from the saved results (CPU only).

Outputs PNG files (200 dpi) to outputs/figures/:
  fig_e3_placement.png   placement ablation (lr 5e-4 and lr 1e-3)
  fig_e3_rank.png        rank ablation (alpha=2r)
  fig_e3_lr.png          learning-rate sweep
  fig_train_curves.png   UCM val CIDEr curves (3-seed mean +/- sd)
  fig_e6_scatter.png     candidate-level human score vs CIDEr / CLIPScore
  fig_e8_notes.png       error-note keyword counts per system
  fig_perturb.png        perturbation: relative metric drop
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "outputs", "figures")
os.makedirs(OUT, exist_ok=True)
RUNS = os.path.join(ROOT, "outputs", "runs")


def load_eval(name):
    return json.load(open(os.path.join(ROOT, "outputs", "eval_%s_test.json" % name), encoding="utf-8"))["scores"]


def bar_labels(ax, bars, fmt="%.2f"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, fmt % b.get_height(),
                ha="center", va="bottom", fontsize=8)


def fig_e3_placement():
    names = ["A", "B", "AB", "ABC", "ABCD"]
    v5 = [load_eval("ucm_lora_A_r16_lr5e-4")["CIDEr"], load_eval("ucm_lora_B_r16_lr5e-4")["CIDEr"],
          load_eval("ucm_lora_AB_lr5e-4")["CIDEr"], load_eval("ucm_lora_ABC_r16_lr5e-4")["CIDEr"],
          load_eval("ucm_lora_ABCD_lr5e-4")["CIDEr"]]
    v1 = [None, None, load_eval("ucm_lora_AB_r16_lr1e-3")["CIDEr"], load_eval("ucm_lora_ABC_r16_lr1e-3")["CIDEr"],
          load_eval("ucm_lora_ABCD_lr1e-3")["CIDEr"]]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    b1 = ax.bar(x - w / 2, v5, w, label="lr 5e-4", color="#9ecae1")
    b2 = ax.bar(x + w / 2, [v if v is not None else 0 for v in v1], w, label="lr 1e-3", color="#2b6cb0")
    bar_labels(ax, b1)
    for i, v in enumerate(v1):
        if v is not None:
            ax.text(x[i] + w / 2, v + 0.03, "%.2f" % v, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Test CIDEr (UCM, seed 42)")
    ax.set_title("LoRA placement ablation (r=16, alpha=32)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e3_placement.png"))
    plt.close(fig)


def fig_e3_rank():
    ranks = [4, 8, 16, 32, 64]
    vals = [load_eval(n)["CIDEr"] for n in ["ucm_lora_ABCD_r4_lr5e-4", "ucm_lora_ABCD_r8_lr5e-4",
                                            "ucm_lora_ABCD_lr5e-4", "ucm_lora_ABCD_r32_lr5e-4",
                                            "ucm_lora_ABCD_r64_lr5e-4"]]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    bars = ax.bar([str(r) for r in ranks], vals, color=["#9ecae1"] * 5)
    bars[2].set_color("#2b6cb0")
    bar_labels(ax, bars)
    ax.axvline(2.5, color="gray", ls="--", lw=0.8)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.text(0.02, 0.96, "5% param budget\n(> r16 exceeds)", transform=ax.transAxes,
            ha="left", va="top", fontsize=7, color="gray")
    ax.set_xlabel("LoRA rank r (alpha = 2r, lr 5e-4)")
    ax.set_ylabel("Test CIDEr (UCM, seed 42)")
    ax.set_title("Rank ablation (ABCD)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e3_rank.png"))
    plt.close(fig)


def fig_e3_lr():
    lrs = [2e-4, 3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3]
    vals = [load_eval("ucm_lora_ABCD_lr2e-4_head")["CIDEr"], load_eval("ucm_lora_ABCD_lr3e-4")["CIDEr"],
            load_eval("ucm_lora_ABCD_lr5e-4")["CIDEr"], load_eval("ucm_lora_ABCD_lr1e-3")["CIDEr"],
            load_eval("ucm_lora_ABCD_lr1.5e-3")["CIDEr"], load_eval("ucm_lora_ABCD_lr2e-3")["CIDEr"]]
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(range(len(lrs)), vals, marker="o", color="#2b6cb0")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.06, "%.2f" % v, ha="center", fontsize=8)
    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels(["2e-4*", "3e-4", "5e-4", "1e-3", "1.5e-3", "2e-3"])
    ax.set_ylim(min(vals) - 0.12, max(vals) + 0.16)
    ax.set_xlabel("Learning rate (* 2e-4 uses train_head=True)")
    ax.set_ylabel("Test CIDEr (UCM, seed 42)")
    ax.set_title("Learning-rate sweep (ABCD, r=16)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e3_lr.png"))
    plt.close(fig)


def curves_for(prefixes):
    arr = []
    for n in prefixes:
        rows = [json.loads(x) for x in open(os.path.join(RUNS, n, "train_log.jsonl")) if x.strip()]
        arr.append([r["val_CIDEr"] for r in rows])
    a = np.array(arr, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1)


def fig_train_curves():
    groups = {
        "full FT (3 seeds)": ["ucm_full_s42", "ucm_full_s1024", "ucm_full_s2026"],
        "LoRA ABCD lr 1e-3 (3 seeds)": ["ucm_lora_ABCD_lr1e-3", "ucm_lora_ABCD_s1024", "ucm_lora_ABCD_s2026"],
        "LoRA AB lr 1e-4 (3 seeds)": ["ucm_lora_AB_s42", "ucm_lora_AB_s1024", "ucm_lora_AB_s2026"],
    }
    colors = ["#2b6cb0", "#dd6b20", "#718096"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ep = np.arange(1, 16)
    for (label, names), c in zip(groups.items(), colors):
        m, s = curves_for(names)
        ax.plot(ep, m, marker="o", ms=3, label=label, color=c)
        ax.fill_between(ep, m - s, m + s, color=c, alpha=0.15)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CIDEr (greedy)")
    ax.set_title("UCM validation curves (mean +/- sd over 3 seeds)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
              frameon=False, handlelength=1.6, columnspacing=1.2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_train_curves.png"), bbox_inches="tight")
    plt.close(fig)


def fig_e6_scatter():
    from pycocoevalcap.cider.cider_scorer import CiderScorer
    from metrics.ref_metrics import tokenize_caption
    from metrics.ref_free import CLIPScorer
    from PIL import Image

    he = os.path.join(ROOT, "outputs", "human_eval")
    items = list(csv.DictReader(open(os.path.join(he, "items.csv"), encoding="utf-8-sig")))
    key = list(csv.DictReader(open(os.path.join(he, "answer_key.csv"), encoding="utf-8-sig")))
    kmap = {(r["item_id"], r["slot"]): r for r in key}
    recs = json.load(open(os.path.join(ROOT, "data", "processed", "ucm", "test.json"), encoding="utf-8"))
    refs_by_id = {r["image_id"]: r["captions"] for r in recs}
    rows = []
    for r in items:
        k = kmap[(r["item_id"], r["slot"])]
        tot = (int(r["relevance"]) + int(r["accuracy"]) + int(r["fluency"])) / 3.0
        rows.append((k["image_id"], r["caption"], tot))
    sc = CiderScorer()
    for iid, cap, _ in rows:
        sc.cook_append(tokenize_caption(cap), [tokenize_caption(c) for c in refs_by_id[iid]])
    _, per = sc.compute_score()
    per = np.asarray(per, dtype=float)
    human = np.array([t for _, _, t in rows])

    # CLIPScore
    clip = CLIPScorer(os.path.join(ROOT, "models", "clip-vit-base-patch32"), device="cpu")
    ids50 = sorted(set(r[0] for r in rows))
    id_order = [r["image_id"] for r in recs if r["image_id"] in set(ids50)]
    imgs = [Image.open(os.path.join(ROOT, "data", "processed", "ucm", "images", r["filename"])).convert("RGB")
            for r in recs if r["image_id"] in set(ids50)]
    feats = clip.image_features(imgs)
    idx = {iid: k for k, iid in enumerate(id_order)}
    tfeats = clip.text_features([c for _, c, _ in rows])
    ifeats = feats[[idx[iid] for iid, _, _ in rows]]
    cs = (2.5 * (ifeats * tfeats).sum(dim=-1).clamp(min=0)).numpy()

    from scipy.stats import spearmanr
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    rho1 = spearmanr(human, per).statistic
    rho2 = spearmanr(human, cs).statistic
    axes[0].scatter(per, human, s=10, alpha=0.45, color="#2b6cb0")
    axes[0].set_xlabel("Candidate CIDEr")
    axes[0].set_ylabel("Human score (1-5 avg)")
    axes[0].set_title("CIDEr  rho=%.3f" % rho1)
    axes[1].scatter(cs, human, s=10, alpha=0.45, color="#dd6b20")
    axes[1].set_xlabel("CLIPScore")
    axes[1].set_ylabel("Human score (1-5 avg)")
    axes[1].set_title("CLIPScore  rho=%.3f" % rho2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e6_scatter.png"))
    plt.close(fig)


def fig_e8_notes():
    d = json.load(open(os.path.join(ROOT, "outputs", "human_eval_analysis.json"), encoding="utf-8"))["note_keywords"]
    systems = ["zero-shot", "linear", "lora_AB", "lora_ABCD", "full"]
    cats = ["repeat", "grammar", "wrong_scene", "hallucination", "count_density", "spatial"]
    labels = ["repeat", "grammar/trunc", "wrong scene", "hallucination", "count/density", "spatial"]
    colors = ["#c53030", "#dd6b20", "#3182ce", "#805ad5", "#38a169", "#718096"]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    bottom = np.zeros(len(systems))
    for c, lab, col in zip(cats, labels, colors):
        vals = np.array([d[s].get(c, 0) for s in systems], dtype=float)
        ax.barh(systems, vals, left=bottom, label=lab, color=col, height=0.6)
        bottom += vals
    ax.set_xlabel("Number of candidates with the note keyword (out of 50)")
    ax.set_title("Human error notes by system (UCM, 50 images)")
    ax.legend(fontsize=7, ncol=3, loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_e8_notes.png"))
    plt.close(fig)


def fig_perturb():
    d = json.load(open(os.path.join(ROOT, "outputs", "e6_perturb_ucm.json"), encoding="utf-8"))["variants"]
    order = ["trunc", "repeat", "shuffle", "mismatch", "template", "generic"]
    base = d["base"]
    c_rel = [d[k]["CIDEr"] / base["CIDEr"] for k in order]
    cs_rel = [d[k]["CLIPScore"] / base["CLIPScore"] for k in order]
    mrr_rel = [d[k]["MRR"] / base["MRR"] for k in order]
    x = np.arange(len(order))
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(x - w, c_rel, w, label="CIDEr", color="#2b6cb0")
    ax.bar(x, cs_rel, w, label="CLIPScore", color="#dd6b20")
    ax.bar(x + w, mrr_rel, w, label="MRR", color="#38a169")
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Score / base score")
    ax.set_title("Perturbation test on UCM (same predictions, controlled corruption)")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_perturb.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    fig_e3_placement()
    fig_e3_rank()
    fig_e3_lr()
    fig_train_curves()
    fig_e6_scatter()
    fig_e8_notes()
    fig_perturb()
    print("figures written to", OUT)
    for f in sorted(os.listdir(OUT)):
        print(" ", f)


if __name__ == "__main__":
    main()
