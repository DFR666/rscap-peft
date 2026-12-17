"""Collect every finished run into a single table.

Scans outputs/runs/<name>/ (args.json + train_log.jsonl) and the matching
outputs/eval_<name>_test.json, then writes outputs/summary_runs.json and
prints a markdown table sorted by dataset / mode.
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "outputs", "runs")
OUT = os.path.join(ROOT, "outputs", "summary_runs.json")


def load_run(name):
    d = os.path.join(RUNS, name)
    args_p = os.path.join(d, "args.json")
    log_p = os.path.join(d, "train_log.jsonl")
    if not (os.path.isfile(args_p) and os.path.isfile(log_p)):
        return None
    args = json.load(open(args_p, encoding="utf-8"))
    rows = [json.loads(x) for x in open(log_p, encoding="utf-8") if x.strip()]
    if not rows:
        return None
    best = max(rows, key=lambda r: r["val_CIDEr"])
    rec = {
        "name": name,
        "data": args.get("data"),
        "mode": args.get("mode"),
        "seed": args.get("seed"),
        "placements": args.get("placements") if args.get("mode") == "lora" else "",
        "r": args.get("r") if args.get("mode") == "lora" else None,
        "alpha": args.get("alpha") if args.get("mode") == "lora" else None,
        "lr": args.get("lr"),
        "epochs": len(rows),
        "best_ep": best["epoch"],
        "best_val": round(best["val_CIDEr"], 4),
        "peak_gb": rows[-1].get("peak_gb"),
        "b4": None,
        "rl": None,
        "cider": None,
    }
    ev = os.path.join(ROOT, "outputs", f"eval_{name}_test.json")
    if os.path.isfile(ev):
        s = json.load(open(ev, encoding="utf-8"))["scores"]
        rec["b4"] = round(s["Bleu_4"], 4)
        rec["rl"] = round(s["ROUGE_L"], 4)
        rec["cider"] = round(s["CIDEr"], 4)
    return rec


def main():
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        if name.startswith("_") or name.startswith("smoke"):
            continue
        rec = load_run(name)
        if rec:
            out.append(rec)
    order = {"ucm": 0, "sydney": 1, "rsicd": 2}
    out.sort(key=lambda r: (order.get(r["data"], 9), r["mode"] or "", r["name"]))
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)

    print("| run | data | mode | placement | r | lr | seed | best_ep | val CIDEr | BLEU-4 | ROUGE-L | test CIDEr |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out:
        def f(v):
            return "" if v is None else f"{v:.4f}"
        print(f"| {r['name']} | {r['data']} | {r['mode']} | {r['placements']} | {r['r'] or ''} | "
              f"{r['lr']:g} | {r['seed']} | {r['best_ep']} | {f(r['best_val'])} | {f(r['b4'])} | "
              f"{f(r['rl'])} | {f(r['cider'])} |")
    print(f"\n{len(out)} runs -> {OUT}")


if __name__ == "__main__":
    main()
