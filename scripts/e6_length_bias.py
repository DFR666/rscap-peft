"""E6 extension: caption-length and repetition bias of CLIPScore vs human scores.

Uses the 300 human-rated candidates (UCM, 50 images x 6 candidates).
Reports:
  - Spearman of length / repetition with CLIPScore and human content score
  - partial Spearman (CLIPScore, human content | length, repetition)
  - stratified Spearman by caption-length bucket
  - mean CLIPScore / human content per length bucket
Writes outputs/e6_length_bias.json.
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from metrics.ref_free import CLIPScorer  # noqa: E402

HE = os.path.join(ROOT, "outputs", "human_eval")


def rep2(text):
    toks = text.lower().split()
    if len(toks) < 3:
        return 0.0
    g = [tuple(toks[i:i + 2]) for i in range(len(toks) - 1)]
    from collections import Counter
    c = Counter(g)
    return sum(v - 1 for v in c.values() if v > 1) / len(g)


def partial_spearman(x, y, controls):
    """Rank-based partial correlation of x,y controlling for columns of controls."""
    def rank(a):
        return np.argsort(np.argsort(a)).astype(float)
    rx, ry = rank(x), rank(y)
    C = np.stack([np.ones_like(rx)] + [rank(c) for c in controls], axis=1)
    bx = np.linalg.lstsq(C, rx, rcond=None)[0]
    by = np.linalg.lstsq(C, ry, rcond=None)[0]
    ex = rx - C @ bx
    ey = ry - C @ by
    return float(np.corrcoef(ex, ey)[0, 1])


def main():
    items = list(csv.DictReader(open(os.path.join(HE, "items.csv"), encoding="utf-8-sig")))
    key = list(csv.DictReader(open(os.path.join(HE, "answer_key.csv"), encoding="utf-8-sig")))
    kmap = {(r["item_id"], r["slot"]): r for r in key}
    recs = json.load(open(os.path.join(ROOT, "data", "processed", "ucm", "test.json"), encoding="utf-8"))
    id2file = {r["image_id"]: r["filename"] for r in recs}
    ids = sorted({kmap[(r["item_id"], r["slot"])]["image_id"] for r in items})
    order = [i for i in ids]
    imgs = [Image.open(os.path.join(ROOT, "data", "processed", "ucm", "images", id2file[i])).convert("RGB") for i in order]
    clip = CLIPScorer(os.path.join(ROOT, "models", "clip-vit-base-patch32"), device="cpu")
    feats = clip.image_features(imgs)
    idx = {iid: k for k, iid in enumerate(order)}
    tfeats = clip.text_features([r["caption"] for r in items])
    ifeats = feats[[idx[kmap[(r["item_id"], r["slot"])]["image_id"]] for r in items]]
    cs = (2.5 * (ifeats * tfeats).sum(dim=-1).clamp(min=0)).numpy()

    rows = []
    for k, r in enumerate(items):
        rel, acc, flu = int(r["relevance"]), int(r["accuracy"]), int(r["fluency"])
        rows.append({
            "system": kmap[(r["item_id"], r["slot"])]["system"],
            "len": len(r["caption"].split()),
            "rep2": rep2(r["caption"]),
            "content": (rel + acc) / 2.0,
            "fluency": flu,
            "clip": float(cs[k]),
        })
    L = np.array([r["len"] for r in rows], float)
    R = np.array([r["rep2"] for r in rows], float)
    C = np.array([r["content"] for r in rows], float)
    F = np.array([r["fluency"] for r in rows], float)
    CS = np.array([r["clip"] for r in rows], float)

    out = {}
    def sp(a, b):
        return round(float(spearmanr(a, b).statistic), 4)
    out["spearman"] = {
        "clip_vs_len": sp(CS, L), "clip_vs_rep2": sp(CS, R),
        "content_vs_len": sp(C, L), "content_vs_rep2": sp(C, R),
        "clip_vs_content": sp(CS, C), "clip_vs_fluency": sp(CS, F),
    }
    out["partial_spearman_clip_content_given_len_rep2"] = round(partial_spearman(CS, C, [L, R]), 4)
    out["partial_spearman_clip_content_given_len"] = round(partial_spearman(CS, C, [L]), 4)
    out["partial_spearman_clip_fluency_given_len"] = round(partial_spearman(CS, F, [L]), 4)

    buckets = [("short (<10)", L < 10), ("medium (10-14)", (L >= 10) & (L < 14)), ("long (>=14)", L >= 14)]
    out["buckets"] = {}
    print("\n== E6 length/repetition bias (n=300 candidates) ==")
    for name, m in buckets:
        if m.sum() < 5:
            continue
        rho = spearmanr(CS[m], C[m]).statistic
        out["buckets"][name] = {
            "n": int(m.sum()), "clip_mean": round(float(CS[m].mean()), 4), "content_mean": round(float(C[m].mean()), 3),
            "spearman_clip_content": round(float(rho), 4),
        }
        print("%-14s n=%3d  CLIPScore=%.4f  human_content=%.3f  rho(clip,content)=%.3f"
              % (name, m.sum(), CS[m].mean(), C[m].mean(), rho))
    print("\nSpearman:")
    for k, v in out["spearman"].items():
        print("  %-22s %+.4f" % (k, v))
    print("partial clip~content | len,rep2: %+.4f  (| len only: %+.4f)" % (
        out["partial_spearman_clip_content_given_len_rep2"], out["partial_spearman_clip_content_given_len"]))
    print("partial clip~fluency | len: %+.4f" % out["partial_spearman_clip_fluency_given_len"])

    # per-system length / CLIPScore / human content
    print("\nPer-system mean length and scores:")
    print("%-12s %6s %8s %8s %8s" % ("system", "len", "rep2", "content", "CLIPScore"))
    out["per_system"] = {}
    for s in ["zero-shot", "linear", "lora_AB", "lora_ABCD", "full", "neg_mismatch"]:
        m = np.array([r["system"] == s for r in rows])
        if m.sum() == 0:
            continue
        out["per_system"][s] = {"len": round(float(L[m].mean()), 2), "rep2": round(float(R[m].mean()), 4),
                                "content": round(float(C[m].mean()), 3), "clip": round(float(CS[m].mean()), 4)}
        print("%-12s %6.1f %8.4f %8.3f %8.4f" % (s, L[m].mean(), R[m].mean(), C[m].mean(), CS[m].mean()))

    json.dump(out, open(os.path.join(ROOT, "outputs", "e6_length_bias.json"), "w"), indent=2)
    print("\nsaved outputs/e6_length_bias.json")


if __name__ == "__main__":
    main()
