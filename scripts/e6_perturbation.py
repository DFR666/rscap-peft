"""E6 perturbation test: how do reference-based and reference-free metrics
react to controlled degradations of the same predictions?

Variants built from the full-FT test predictions of one dataset:
  base       original predictions
  trunc      first 5 words only (content loss)
  repeat     sentence duplicated (fluency / redundancy error)
  shuffle    word order shuffled (grammar destroyed, bag of words kept)
  mismatch   prediction of a different image (relevance destroyed)
  template   one fixed generic sentence for every image
  generic    very short generic caption for every image
  oracle     first reference caption (upper bound)

Writes perturbed prediction files to outputs/perturb/ (usable with
compute_ref_free.py) and reference-based scores to outputs/e6_perturb_{data}.json.
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from metrics.ref_metrics import score_captions  # noqa: E402

TEMPLATE_SENT = "there are some buildings and trees in this area ."
GENERIC_SENT = "there is a scene in this image ."


def build_variants(recs, preds, seed=0):
    rng = random.Random(seed)
    ids = [r["image_id"] for r in recs]
    v = {}
    v["base"] = {i: preds[i] for i in ids}
    v["trunc"] = {i: " ".join(preds[i].split()[:5]) for i in ids}
    v["repeat"] = {i: preds[i].strip() + " " + preds[i].strip() for i in ids}
    sh = {}
    for i in ids:
        w = preds[i].split()
        rng.shuffle(w)
        sh[i] = " ".join(w)
    v["shuffle"] = sh
    mis = {}
    for k, i in enumerate(ids):
        other = ids[(k + 1 + rng.randrange(len(ids) - 1)) % len(ids)]
        mis[i] = preds[other]
    v["mismatch"] = mis
    v["template"] = {i: TEMPLATE_SENT for i in ids}
    v["generic"] = {i: GENERIC_SENT for i in ids}
    v["oracle"] = {r["image_id"]: r["captions"][0] for r in recs}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    recs = json.load(open(os.path.join(ROOT, "data", "processed", args.data, "test.json"), encoding="utf-8"))
    preds = json.load(open(args.base, encoding="utf-8"))["predictions"]
    refs = {r["image_id"]: r["captions"] for r in recs}
    variants = build_variants(recs, preds, args.seed)

    pdir = os.path.join(ROOT, "outputs", "perturb")
    os.makedirs(pdir, exist_ok=True)
    out = {"data": args.data, "base": os.path.basename(args.base), "variants": {}}
    print("\n== %s perturbation test (base=%s) ==" % (args.data, os.path.basename(args.base)))
    print("%-10s %8s %8s %8s %8s" % ("variant", "BLEU-4", "ROUGE-L", "CIDEr", "dCIDEr"))
    base_c = None
    for name, p in variants.items():
        json.dump({"predictions": p}, open(os.path.join(pdir, "%s_%s.json" % (args.data, name)), "w", encoding="utf-8"))
        sc = score_captions({i: [p[i]] for i in p}, refs, with_java_metrics=False)
        if base_c is None:
            base_c = sc["CIDEr"]
        row = {"Bleu_4": round(sc["Bleu_4"], 4), "ROUGE_L": round(sc["ROUGE_L"], 4), "CIDEr": round(sc["CIDEr"], 4)}
        row["dCIDEr_vs_base"] = round(sc["CIDEr"] - base_c, 4)
        out["variants"][name] = row
        print("%-10s %8.4f %8.4f %8.4f %+8.4f" % (name, row["Bleu_4"], row["ROUGE_L"], row["CIDEr"], row["dCIDEr_vs_base"]))

    outp = os.path.join(ROOT, "outputs", "e6_perturb_%s.json" % args.data)
    json.dump(out, open(outp, "w", encoding="utf-8"), indent=2)
    print("saved", outp)
    print("perturbed files in", pdir)


if __name__ == "__main__":
    main()
