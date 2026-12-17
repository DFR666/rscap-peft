"""Leave-one-out CIDEr among the 5 reference captions per image (val vs test).

If a split's reference set agrees less with itself, any model's CIDEr on that
split is mechanically lower.  Same scorer/tokenizer as the main evaluation.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metrics.ref_metrics import score_captions, tokenize_caption

DATA = os.path.join(ROOT, "data", "processed", "rsicd")


def loo_cider(recs):
    hyps = {r["image_id"]: [r["captions"][0]] for r in recs}
    refs = {r["image_id"]: r["captions"][1:] for r in recs}
    return float(score_captions(hyps, refs, with_java_metrics=False)["CIDEr"])


def pair_jaccard(recs):
    tot, n = 0.0, 0
    for r in recs:
        toks = [set(tokenize_caption(c)) for c in r["captions"]]
        for i in range(len(toks)):
            for j in range(i + 1, len(toks)):
                a, b = toks[i], toks[j]
                tot += len(a & b) / max(1, len(a | b))
                n += 1
    return tot / max(1, n)


def main():
    out = {}
    for split in ["train", "val", "test"]:
        recs = json.load(open(os.path.join(DATA, f"{split}.json"), encoding="utf-8"))
        if split == "train":
            recs = recs[:1500]
        out[split] = {
            "n": len(recs),
            "loo_cider": round(loo_cider(recs), 4),
            "pair_jaccard": round(float(pair_jaccard(recs)), 4),
        }
        print(split, out[split], flush=True)
    json.dump(out, open(os.path.join(ROOT, "outputs", "diag_rsicd_ref_agreement.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
