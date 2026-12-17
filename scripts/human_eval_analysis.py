"""E6 human evaluation analysis (UCM, 50 images x 6 candidates).

Reads outputs/human_eval/items.csv (filled by the rater) and answer_key.csv,
then reports:
  - per-system mean/sd of relevance, accuracy, fluency and their average
  - sanity check on the mismatch negative
  - system-level ranking vs reference-based and reference-free metrics
    (CIDEr / BLEU-4 / ROUGE-L on the same 50 images, CLIPScore, MRR)
  - candidate-level (300 captions) Spearman correlation with human scores
  - note keyword counts per system
Writes outputs/human_eval_analysis.json.
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np
from pycocoevalcap.cider.cider_scorer import CiderScorer
from scipy.stats import kendalltau, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from metrics.ref_metrics import score_captions, tokenize_caption  # noqa: E402
from metrics.ref_free import CLIPScorer  # noqa: E402

HE = os.path.join(ROOT, "outputs", "human_eval")
SYS_FILES = {
    "zero-shot": "eval_ucm_test_base.json",
    "linear": "eval_ucm_linear_s42_test.json",
    "lora_AB": "eval_ucm_lora_AB_s42_test.json",
    "lora_ABCD": "eval_ucm_lora_ABCD_lr1e-3_test.json",
    "full": "eval_ucm_full_s42_test.json",
}
DIMS = ["relevance", "accuracy", "fluency"]
NOTE_PAT = {
    "wrong_scene": r"wrong scene|scene",
    "hallucination": r"hallucin|wrong object|made up|not in",
    "repeat": r"repeat|duplicat",
    "count_density": r"count|density|number|many|few",
    "grammar": r"grammar|garbled|truncat|cut|incomplete|fragment",
    "color": r"color|colour",
    "spatial": r"spatial|position|layout|location",
}


def main():
    items = list(csv.DictReader(open(os.path.join(HE, "items.csv"), encoding="utf-8-sig")))
    key = list(csv.DictReader(open(os.path.join(HE, "answer_key.csv"), encoding="utf-8-sig")))
    kmap = {(r["item_id"], r["slot"]): r for r in key}
    recs = json.load(open(os.path.join(ROOT, "data", "processed", "ucm", "test.json"), encoding="utf-8"))
    fname2id = {r["filename"]: r["image_id"] for r in recs}
    refs_by_id = {r["image_id"]: r["captions"] for r in recs}

    rows = []
    for r in items:
        k = kmap[(r["item_id"], r["slot"])]
        rel, acc, flu = int(r["relevance"]), int(r["accuracy"]), int(r["fluency"])
        rows.append({
            "item_id": r["item_id"], "slot": int(r["slot"]), "system": k["system"],
            "image_id": k["image_id"], "image_file": r["image_file"], "caption": r["caption"],
            "relevance": rel, "accuracy": acc, "fluency": flu,
            "total": (rel + acc + flu) / 3.0, "content": (rel + acc) / 2.0, "notes": r["notes"].strip(),
        })

    ids50 = sorted({r["image_id"] for r in rows})
    print("rows=%d images=%d systems=%s" % (len(rows), len(ids50), sorted(set(r["system"] for r in rows))))

    out = {"n_images": len(ids50), "n_candidates": len(rows), "systems": {}, "note_keywords": {}}

    # ---------- per-system human scores ----------
    print("\n== human scores (mean over 50 images) ==")
    print("%-14s %6s %6s %6s %6s   %s" % ("system", "rel", "acc", "flu", "avg", "sd(avg)"))
    for sysname in list(SYS_FILES) + ["neg_mismatch"]:
        sub = [r for r in rows if r["system"] == sysname]
        if not sub:
            continue
        rel = np.mean([r["relevance"] for r in sub])
        acc = np.mean([r["accuracy"] for r in sub])
        flu = np.mean([r["fluency"] for r in sub])
        tot = np.array([r["total"] for r in sub])
        cont = np.array([r["content"] for r in sub])
        out["systems"][sysname] = {
            "n": len(sub), "relevance": round(float(rel), 3), "accuracy": round(float(acc), 3),
            "fluency": round(float(flu), 3), "avg": round(float(tot.mean()), 3), "sd": round(float(tot.std(ddof=1)), 3),
            "content": round(float(cont.mean()), 3),
        }
        print("%-14s %6.3f %6.3f %6.3f %6.3f   %.3f" % (sysname, rel, acc, flu, tot.mean(), tot.std(ddof=1)))

    # ---------- note keywords ----------
    for sysname in list(SYS_FILES) + ["neg_mismatch"]:
        sub = [r for r in rows if r["system"] == sysname]
        if not sub:
            continue
        c = collections.Counter()
        for r in sub:
            low = r["notes"].lower()
            for k, pat in NOTE_PAT.items():
                if re.search(pat, low):
                    c[k] += 1
        out["note_keywords"][sysname] = dict(c)

    # ---------- per-candidate metrics ----------
    # reference-based (CIDEr per candidate via one CiderScorer pass; BLEU-4/ROUGE-L via score_captions)
    sc = CiderScorer()
    for r in rows:
        sc.cook_append(tokenize_caption(r["caption"]), [tokenize_caption(c) for c in refs_by_id[r["image_id"]]])
    _, per_cider = sc.compute_score()
    per_cider = np.asarray(per_cider, dtype=float)

    bleu4 = np.zeros(len(rows))
    rouge = np.zeros(len(rows))
    for k, r in enumerate(rows):
        s = score_captions({"x": [r["caption"]]}, {"x": refs_by_id[r["image_id"]]}, with_java_metrics=False)
        bleu4[k] = s["Bleu_4"]
        rouge[k] = s["ROUGE_L"]

    # reference-free CLIPScore for the 50 images x 6 candidates
    from PIL import Image
    img_dir = os.path.join(ROOT, "data", "processed", "ucm", "images")
    clip = CLIPScorer(os.path.join(ROOT, "models", "clip-vit-base-patch32"), device="cpu")
    imgs = [Image.open(os.path.join(img_dir, r["filename"])).convert("RGB") for r in recs if r["image_id"] in set(ids50)]
    img_ids_order = [r["image_id"] for r in recs if r["image_id"] in set(ids50)]
    feats = clip.image_features(imgs)
    idx_of = {iid: k for k, iid in enumerate(img_ids_order)}
    tfeats = clip.text_features([r["caption"] for r in rows])
    ifeats = feats[[idx_of[r["image_id"]] for r in rows]]
    cos = (ifeats * tfeats).sum(dim=-1).numpy()
    clipscore = (2.5 * np.maximum(cos, 0)).astype(float)

    for k, r in enumerate(rows):
        r["cider"] = float(per_cider[k])
        r["bleu4"] = float(bleu4[k])
        r["rouge"] = float(rouge[k])
        r["clipscore"] = float(clipscore[k])

    # ---------- candidate-level Spearman ----------
    human = np.array([r["total"] for r in rows])
    print("\n== candidate-level Spearman with human average (n=300) ==")
    out["candidate_spearman"] = {}
    for name, arr in [("CIDEr", per_cider), ("BLEU-4", bleu4), ("ROUGE-L", rouge), ("CLIPScore", clipscore)]:
        rho, p = spearmanr(human, arr)
        out["candidate_spearman"][name] = {"rho": round(float(rho), 4), "p": float(p)}
        print("%-10s rho=%.4f p=%.3g" % (name, rho, p))
    content = np.array([r["content"] for r in rows])
    for name, arr in [("CIDEr", per_cider), ("BLEU-4", bleu4), ("ROUGE-L", rouge), ("CLIPScore", clipscore)]:
        rho, p = spearmanr(content, arr)
        out["candidate_spearman"]["content_vs_" + name] = {"rho": round(float(rho), 4), "p": float(p)}
        print("content vs %-10s rho=%.4f p=%.3g" % (name, rho, p))
    for dim in DIMS:
        rho, p = spearmanr([r[dim] for r in rows], clipscore)
        out["candidate_spearman"]["CLIPScore_vs_" + dim] = {"rho": round(float(rho), 4), "p": float(p)}
        print("CLIPScore vs %-9s rho=%.4f p=%.3g" % (dim, rho, p))

    # ---------- system-level metrics on the same 50 images ----------
    sys_names = list(SYS_FILES)
    sys_human = {s: out["systems"][s]["avg"] for s in sys_names}
    sys_content = {s: out["systems"][s]["content"] for s in sys_names}
    sys_metrics = {s: {} for s in sys_names}
    # CLIPScore / reference metrics per system on the 50-image subset
    # load full predictions and slice to ids50
    preds_by_sys = {}
    for s, fn in SYS_FILES.items():
        preds = json.load(open(os.path.join(ROOT, "outputs", fn), encoding="utf-8"))["predictions"]
        preds_by_sys[s] = {iid: preds[iid] for iid in ids50}
    # negative sample: build from rows (neg_mismatch predictions)
    neg_pred = {r["image_id"]: r["caption"] for r in rows if r["system"] == "neg_mismatch"}
    if len(neg_pred) == len(ids50):
        preds_by_sys["neg_mismatch"] = neg_pred
        sys_human["neg_mismatch"] = out["systems"]["neg_mismatch"]["avg"]
        sys_content["neg_mismatch"] = out["systems"]["neg_mismatch"]["content"]

    # CLIP features for each system's 50 captions
    all_sys = list(preds_by_sys)
    ref50 = {iid: refs_by_id[iid] for iid in ids50}
    for s in all_sys:
        hyps = {iid: [preds_by_sys[s][iid]] for iid in ids50}
        sc_ref = score_captions(hyps, ref50, with_java_metrics=False)
        sys_metrics[s] = {"CIDEr": round(sc_ref["CIDEr"], 4), "BLEU-4": round(sc_ref["Bleu_4"], 4), "ROUGE-L": round(sc_ref["ROUGE_L"], 4)}
        # CLIPScore on the 50 images (reuse feats)
        tf = clip.text_features([preds_by_sys[s][iid] for iid in img_ids_order])
        cs = (2.5 * (feats * tf).sum(dim=-1).clamp(min=0)).mean().item()
        sys_metrics[s]["CLIPScore"] = round(float(cs), 4)

    # system-level Kendall tau / Spearman (5 systems; then with negative = 6)
    out["system_level"] = {}
    print("\n== system-level ranking (human avg vs metrics) ==")
    print("%-14s %6s %8s %8s %8s %8s" % ("system", "human", "CIDEr", "BLEU-4", "ROUGE-L", "CLIPScore"))
    for s in all_sys:
        m = sys_metrics[s]
        print("%-14s %6.3f %8.4f %8.4f %8.4f %8.4f" % (s, sys_human[s], m["CIDEr"], m["BLEU-4"], m["ROUGE-L"], m["CLIPScore"]))
    for tag, names in [("5sys", sys_names), ("6sys_with_neg", all_sys)]:
        for htag, hdict in [("total", sys_human), ("content", sys_content)]:
            hv = [hdict[s] for s in names]
            for metric in ["CIDEr", "BLEU-4", "ROUGE-L", "CLIPScore"]:
                mv = [sys_metrics[s][metric] for s in names]
                tau, pt = kendalltau(hv, mv)
                rho, pr = spearmanr(hv, mv)
                out["system_level"].setdefault(tag + "_" + htag, {})[metric] = {"kendall_tau": round(float(tau), 4), "p_tau": float(pt),
                                                                                "spearman_rho": round(float(rho), 4), "p_rho": float(pr)}
                print("%-14s %-7s %-8s kendall_tau=%+.4f p=%.3f | spearman_rho=%+.4f p=%.3f" % (tag, htag, metric, tau, pt, rho, pr))

    json.dump(out, open(os.path.join(ROOT, "outputs", "human_eval_analysis.json"), "w", encoding="utf-8"), indent=2)
    print("\nsaved outputs/human_eval_analysis.json")


if __name__ == "__main__":
    main()
