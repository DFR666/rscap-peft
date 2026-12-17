"""Toy sanity check for the reference metric wrapper (no Java metrics)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metrics.ref_metrics import score_captions

refs = {
    0: ["a large airplane is parked at an airport ."],
    1: ["many buildings are surrounded by green trees ."],
    2: ["a river flows through the middle of a city ."],
}
hyps = {
    0: ["a large airplane is parked at an airport ."],
    1: ["many buildings are surrounded by green trees ."],
    2: ["a river flows through the middle of a city ."],
}

s = score_captions(hyps, refs, with_java_metrics=False)
for k, v in s.items():
    print("%-8s %.4f" % (k, v))

assert s["Bleu_4"] > 0.99 and s["ROUGE_L"] > 0.99 and s["CIDEr"] > 0.99, "identical captions should score near 1"
print("metric check ok")
