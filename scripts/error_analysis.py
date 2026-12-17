"""Error and style analysis of test-set predictions (E8).

Computes, per system: diversity (unique ratio, repeated n-grams), template
usage, lexical overlap with the reference set, coverage of colour / number /
spatial / scene words, per-image CIDEr distribution and CIDEr by reference
length bucket.  Pure CPU, reuses the evaluation predictions.

Usage:
  python scripts/error_analysis.py --data ucm \
      --sys zero-shot=outputs/eval_ucm_test_base.json \
      --sys full_s42=outputs/eval_ucm_full_s42_test.json ...
"""
import argparse
import json
import os
import re
import statistics as st
import sys
from collections import Counter

import numpy as np
from pycocoevalcap.cider.cider_scorer import CiderScorer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from metrics.ref_metrics import tokenize_caption  # noqa: E402

COLORS = {"white", "black", "red", "green", "blue", "yellow", "brown", "gray",
          "grey", "orange", "pink", "purple", "silver", "golden", "dark", "light"}
NUMBERS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
           "eleven", "twelve", "many", "several", "some", "few", "pair", "couple",
           "lots", "one", "single", "multiple", "numerous"}
SPATIAL = {"left", "right", "top", "bottom", "middle", "center", "centre", "front",
           "behind", "near", "beside", "between", "above", "below", "under", "across",
           "along", "around", "corner", "side", "edge", "next", "adjacent", "surrounded"}
SCENE = {"farmland", "buildings", "building", "cars", "car", "trees", "tree", "forest",
         "river", "water", "road", "roads", "houses", "house", "grass", "grassland",
         "beach", "mountain", "mountains", "ocean", "sea", "airplane", "airplanes",
         "airport", "runway", "bridge", "boats", "boat", "harbor", "parking", "lot",
         "tennis", "court", "baseball", "diamond", "golf", "course", "chaparral",
         "residential", "commercial", "industrial", "agricultural", "agriculture",
         "stadium", "pond", "freeway", "intersection", "overpass", "storage", "tanks",
         "mobile", "home", "sparse", "dense", "medium", "urban", "rural", "sky",
         "snow", "sand", "clouds", "cloud", "plants", "flowers", "field", "fields"}
SPATIAL_BIGRAMS = [("next", "to"), ("in", "front"), ("on", "the", "left"), ("on", "the", "right"),
                   ("top", "of"), ("in", "the", "middle"), ("at", "the", "bottom"),
                   ("close", "to"), ("far", "from"), ("across", "from"), ("part", "of")]


def ngrams(toks, n):
    return [tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))]


def rep_ratio(toks, n=2):
    g = ngrams(toks, n)
    if not g:
        return 0.0
    c = Counter(g)
    rep = sum(v - 1 for v in c.values() if v > 1)
    return rep / len(g)


def max_rep(toks, n=2):
    g = ngrams(toks, n)
    if not g:
        return 0
    return max(Counter(g).values())


def has_phrase(toks, phrase):
    return any(tuple(toks[i:i + len(phrase)]) == phrase for i in range(max(0, len(toks) - len(phrase) + 1)))


def word_set_score(ref_toks, hyp_toks, vocab):
    n = len(hyp_toks)
    in_ref = [bool(set().union(*[set(t) for t in rt]) & vocab) for rt in ref_toks]
    in_pred = [bool(set(ht) & vocab) for ht in hyp_toks]
    ref_hit = sum(1 for a in in_ref if a)
    both = sum(1 for a, b in zip(in_ref, in_pred) if a and b)
    pred_hit = sum(1 for b in in_pred if b)
    return {
        "ref_mentions": round(ref_hit / n, 4),
        "coverage_given_ref": round(both / max(1, ref_hit), 4),
        "pred_mentions": round(pred_hit / n, 4),
        "precision_given_pred": round(both / max(1, pred_hit), 4),
        "pred_only": round(sum(1 for a, b in zip(in_ref, in_pred) if b and not a) / n, 4),
    }


def analyze(data, systems):
    recs = json.load(open(os.path.join(ROOT, "data", "processed", data, "test.json"), encoding="utf-8"))
    ids = [r["image_id"] for r in recs]
    ref_raw = [[tokenize_caption(c) for c in r["captions"]] for r in recs]
    ref_toks = [[t.lower().split() for t in rt] for rt in ref_raw]
    ref_lens = [st.mean(len(t) for t in rt) for rt in ref_toks]

    out = {"data": data, "n_images": len(recs), "systems": {}}
    for name, path in systems:
        preds = json.load(open(path, encoding="utf-8"))["predictions"]
        hyp_raw = [tokenize_caption(preds[i]) for i in ids]
        hyp_toks = [t.lower().split() for t in hyp_raw]
        lens = [len(t) for t in hyp_toks]

        # per-image CIDEr (full-test idf, same scorer as evaluation)
        sc = CiderScorer()
        for k, r in enumerate(recs):
            sc.cook_append(hyp_raw[k], ref_raw[k])
        _, per = sc.compute_score()
        per = np.asarray(per, dtype=float)

        # lexical overlap: token-level F1 against the union of the 5 refs
        f1s, precs, recs_ = [], [], []
        for k, ht in enumerate(hyp_toks):
            ref_union = set().union(*[set(t) for t in ref_toks[k]])
            hs = set(ht)
            tp = len(hs & ref_union)
            p = tp / max(1, len(hs))
            r = tp / max(1, len(ref_union))
            precs.append(p)
            recs_.append(r)
            f1s.append(2 * p * r / max(1e-9, p + r))

        sent = Counter(preds[i].strip() for i in ids)
        repeated_sent = sum(v for v in sent.values() if v >= 3)
        top_templates = [{"caption": s, "count": c} for s, c in sent.most_common(5)]

        # CIDEr by reference-length bucket
        buckets = {"short(<10)": [], "medium(10-13)": [], "long(>=13)": []}
        for k, rl in enumerate(ref_lens):
            b = "short(<10)" if rl < 10 else ("medium(10-13)" if rl < 13 else "long(>=13)")
            buckets[b].append(float(per[k]))
        bucket_stats = {b: {"n": len(v), "cider_mean": round(float(np.mean(v)), 4)} for b, v in buckets.items() if v}

        # repeated-2gram share of predictions
        rep2 = [rep_ratio(t, 2) for t in hyp_toks]
        rep3 = [rep_ratio(t, 3) for t in hyp_toks]

        # spatial bigram usage in refs vs preds
        sp_ref = sum(1 for k in range(len(recs)) if any(has_phrase(t, p) for t in ref_toks[k] for p in SPATIAL_BIGRAMS))
        sp_pred = sum(1 for k in range(len(recs)) if any(has_phrase(hyp_toks[k], p) for p in SPATIAL_BIGRAMS))

        s = {
            "n": len(ids),
            "unique_ratio": round(len(sent) / len(ids), 4),
            "template3_share": round(repeated_sent / len(ids), 4),
            "top_templates": top_templates,
            "len_mean": round(float(st.mean(lens)), 2),
            "len_median": float(st.median(lens)),
            "len_max": int(max(lens)),
            "rep2_share": round(float(np.mean(rep2)), 4),
            "rep3_share": round(float(np.mean(rep3)), 4),
            "max_rep2": int(max(max_rep(t, 2) for t in hyp_toks)),
            "token_precision": round(float(np.mean(precs)), 4),
            "token_recall": round(float(np.mean(recs_)), 4),
            "token_f1": round(float(np.mean(f1s)), 4),
            "cider_mean": round(float(per.mean()), 4),
            "cider_median": round(float(np.median(per)), 4),
            "cider_p10": round(float(np.percentile(per, 10)), 4),
            "cider_p25": round(float(np.percentile(per, 25)), 4),
            "cider_p75": round(float(np.percentile(per, 75)), 4),
            "cider_p90": round(float(np.percentile(per, 90)), 4),
            "cider_lt0.5_share": round(float((per < 0.5).mean()), 4),
            "cider_by_ref_len": bucket_stats,
            "spatial_phrase_share": {"ref": round(sp_ref / len(ids), 4), "pred": round(sp_pred / len(ids), 4)},
            "colors": word_set_score(ref_toks, hyp_toks, COLORS),
            "numbers": word_set_score(ref_toks, hyp_toks, NUMBERS),
            "spatial": word_set_score(ref_toks, hyp_toks, SPATIAL),
            "scene": word_set_score(ref_toks, hyp_toks, SCENE),
        }
        out["systems"][name] = s

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sys", action="append", default=[], help="name=path to eval json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    systems = []
    for s in args.sys:
        name, path = s.split("=", 1)
        if not os.path.exists(path):
            print("skip missing", path)
            continue
        systems.append((name, path))

    res = analyze(args.data, systems)
    outp = args.out or os.path.join(ROOT, "outputs", "error_analysis_%s.json" % args.data)
    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    hdr = ("%-22s %5s %5s %5s %5s %5s %5s %5s %6s %6s %6s %6s %5s"
           % ("system", "uniq", "tpl3", "len", "rep2", "tokF1", "colC", "numC", "cider", "med", "p10", "p90", "<0.5"))
    print("\n== %s (n=%d) ==" % (args.data, res["n_images"]))
    print(hdr)
    for name, s in res["systems"].items():
        print("%-22s %5.3f %5.3f %5.1f %5.3f %5.3f %5.3f %5.3f %6.3f %6.3f %6.3f %6.3f %5.3f"
              % (name, s["unique_ratio"], s["template3_share"], s["len_mean"], s["rep2_share"],
                 s["token_f1"], s["colors"]["coverage_given_ref"], s["numbers"]["coverage_given_ref"],
                 s["cider_mean"], s["cider_median"], s["cider_p10"], s["cider_p90"], s["cider_lt0.5_share"]))
    print("\nspatial phrase share (ref/pred) and scene coverage:")
    for name, s in res["systems"].items():
        print("%-22s spatial ref=%.3f pred=%.3f | scene cov=%.3f | color pred-only=%.3f num pred-only=%.3f"
              % (name, s["spatial_phrase_share"]["ref"], s["spatial_phrase_share"]["pred"],
                 s["scene"]["coverage_given_ref"], s["colors"]["pred_only"], s["numbers"]["pred_only"]))
    print("\nCIDEr by ref length:")
    for name, s in res["systems"].items():
        print("%-22s %s" % (name, " ".join("%s=%.3f(n=%d)" % (b, v["cider_mean"], v["n"])
                                           for b, v in s["cider_by_ref_len"].items())))
    print("saved", outp)


if __name__ == "__main__":
    main()
