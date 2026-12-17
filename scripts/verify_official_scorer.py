"""Cross-check the pure-Python PTB-style normalisation against the official
COCO-caption scorer (pycocoevalcap + Java PTBTokenizer).

Java is provided by the `jdk4py` wheel (portable runtime), so no system JDK
is needed:  pip install jdk4py

Run:  .venv/Scripts/python.exe scripts/verify_official_scorer.py
Writes outputs/scorer_check.json and prints a comparison table.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jdk4py  # noqa: E402

JAVA_HOME = str(jdk4py.JAVA_HOME)
JAVA_BIN = os.path.join(JAVA_HOME, "bin")
os.environ["JAVA_HOME"] = JAVA_HOME
os.environ["PATH"] = JAVA_BIN + os.pathsep + os.environ.get("PATH", "")

from pycocoevalcap.bleu.bleu import Bleu  # noqa: E402
from pycocoevalcap.cider.cider import Cider  # noqa: E402
from pycocoevalcap.rouge.rouge import Rouge  # noqa: E402
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer  # noqa: E402

OUT = os.path.join(ROOT, "outputs")


def load(ds):
    refs = json.load(open(os.path.join(ROOT, "data", "processed", ds, "test.json"), encoding="utf-8"))
    gts = {r["image_id"]: list(r["captions"]) for r in refs}
    return gts


def main():
    systems = {
        "ucm": ["zero", "linear_s42", "lora_AB_s42", "lora_ABCD_lr1e-3", "full_s42"],
        "sydney": ["zero", "linear_s42", "lora_AB_s42", "lora_ABCD_s42", "full_s42"],
        "rsicd": ["zero", "linear_s42", "lora_AB_s42", "lora_ABCD_s42", "full_s42"],
    }
    rows = []
    tok = PTBTokenizer()
    for ds, names in systems.items():
        gts = load(ds)
        for name in names:
            fn = "eval_%s_test_base.json" % ds if name == "zero" else "eval_%s_%s_test.json" % (ds, name)
            p = os.path.join(OUT, fn)
            if not os.path.exists(p):
                print("skip missing", fn)
                continue
            ev = json.load(open(p, encoding="utf-8"))
            res = {k: [{"caption": ev["predictions"][k]}] for k in gts}
            gts_t = tok.tokenize({k: [{"caption": c} for c in v] for k, v in gts.items()})
            res_t = tok.tokenize(res)
            bleu, _ = Bleu(4).compute_score(gts_t, res_t)
            rouge, _ = Rouge().compute_score(gts_t, res_t)
            cider, _ = Cider().compute_score(gts_t, res_t)
            ours = ev["scores"]
            row = {
                "dataset": ds, "system": name,
                "official": {"BLEU-4": round(float(bleu[3]), 4), "ROUGE-L": round(float(rouge), 4), "CIDEr": round(float(cider), 4)},
                "ours": {"BLEU-4": round(float(ours["Bleu_4"]), 4), "ROUGE-L": round(float(ours["ROUGE_L"]), 4), "CIDEr": round(float(ours["CIDEr"]), 4)},
            }
            row["delta"] = {k: round(row["official"][k] - row["ours"][k], 4) for k in row["ours"]}
            rows.append(row)
            print("%-7s %-9s official B4 %.4f RL %.4f CIDEr %.4f | ours B4 %.4f RL %.4f CIDEr %.4f | d %+.4f %+.4f %+.4f" % (
                ds, name, row["official"]["BLEU-4"], row["official"]["ROUGE-L"], row["official"]["CIDEr"],
                row["ours"]["BLEU-4"], row["ours"]["ROUGE-L"], row["ours"]["CIDEr"],
                row["delta"]["BLEU-4"], row["delta"]["ROUGE-L"], row["delta"]["CIDEr"]))
    json.dump({"rows": rows}, open(os.path.join(OUT, "scorer_check.json"), "w"), indent=2)
    print("saved outputs/scorer_check.json")


if __name__ == "__main__":
    main()
