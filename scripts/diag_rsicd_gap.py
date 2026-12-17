"""Quick diagnostics for the RSICD val/test score gap."""
import json
import statistics
import sys
from collections import Counter

sys.path.insert(0, "src")
from metrics.ref_metrics import score_captions, tokenize_caption


def main():
    te = json.load(open("data/processed/rsicd/test.json", encoding="utf-8"))
    va = json.load(open("data/processed/rsicd/val.json", encoding="utf-8"))
    refs = {r["image_id"]: r["captions"] for r in te}
    preds = json.load(open("outputs/eval_rsicd_full_s42_test.json", encoding="utf-8"))["predictions"]

    print("pred len mean", round(statistics.mean(len(v.split()) for v in preds.values()), 1))
    print("pred unique", len(set(preds.values())), "/", len(preds))

    const = "many planes are parked in an airport ."
    h = {k: [const] for k in refs}
    print("CONST", {k: round(v, 3) for k, v in score_captions(h, refs, with_java_metrics=False).items()})

    alltok = Counter()
    for v in refs.values():
        for c in v:
            alltok.update(tokenize_caption(c).split())
    print("test ref vocab", len(alltok), "top", alltok.most_common(8))

    alltok_v = Counter()
    for r in va:
        for c in r["captions"]:
            alltok_v.update(tokenize_caption(c).split())
    print("val ref vocab", len(alltok_v), "top", alltok_v.most_common(8))

    # how many test refs contain the word 'airport' vs val
    for name, rs in [("val", va), ("test", te)]:
        caps = [c for r in rs for c in r["captions"]]
        uniq = len(set(c.strip().lower() for c in caps))
        print(name, "captions", len(caps), "unique", uniq, "ratio", round(uniq / len(caps), 3))


if __name__ == "__main__":
    main()
