"""E7 efficiency table: trainable params, checkpoint size, peak GPU memory and
training time per epoch for the three training modes on the three datasets.

Reads args.json / train_log.jsonl from outputs/runs/<name>; writes
outputs/efficiency.json and prints a markdown table.  Inference latency is
measured separately on the GPU (scripts/bench_inference.py).
"""
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "outputs", "runs")

PARAMS = {
    "full": (224_000_000, 100.0),
    "lora": (5_898_240, 2.566),
    "linear": (618_000, 0.276),
}


def names(ds, mode, seeds=(42, 1024, 2026)):
    out = []
    for s in seeds:
        if mode == "full":
            out.append("%s_full_s%d" % (ds, s))
        elif mode == "linear":
            out.append("%s_linear_s%d" % (ds, s))
        else:
            if ds == "ucm" and s == 42:
                out.append("ucm_lora_ABCD_lr1e-3")
            else:
                out.append("%s_lora_ABCD_s%d" % (ds, s))
    return out


def ckpt_size(run_dir):
    for fn in ["adapter_model.safetensors", "model.safetensors"]:
        p = os.path.join(run_dir, fn)
        if os.path.exists(p):
            return os.path.getsize(p) / 1e6
    return None


def main():
    res = {}
    print("| dataset | mode | trainable (M) | % | ckpt (MB) | peak GPU (GB) | s/epoch | train (min) |")
    print("|---|---|---|---|---|---|---|---|")
    for ds in ["ucm", "sydney", "rsicd"]:
        for mode in ["full", "lora", "linear"]:
            peaks, teps, tot, sizes, ok = [], [], [], [], 0
            for n in names(ds, mode):
                d = os.path.join(RUNS, n)
                log = os.path.join(d, "train_log.jsonl")
                if not os.path.exists(log):
                    continue
                rows = [json.loads(x) for x in open(log) if x.strip()]
                if len(rows) < 15:
                    continue
                ok += 1
                peaks.append(max(r["peak_gb"] for r in rows))
                teps.append(st.mean(r["time_s"] for r in rows))
                tot.append(sum(r["time_s"] for r in rows) / 60.0)
                sz = ckpt_size(d)
                if sz:
                    sizes.append(sz)
            if not ok:
                continue
            pm, pct = PARAMS[mode]
            row = {
                "n_seeds": ok, "trainable_M": round(pm / 1e6, 2), "pct": pct,
                "ckpt_MB": round(st.mean(sizes), 1) if sizes else None,
                "peak_gb": round(st.mean(peaks), 2),
                "s_per_epoch": round(st.mean(teps), 1),
                "train_min": round(st.mean(tot), 1),
            }
            res["%s_%s" % (ds, mode)] = row
            print("| %s | %s | %.2f | %.3f | %s | %.2f | %.1f | %.1f |" % (
                ds, mode, row["trainable_M"], pct,
                ("%.1f" % row["ckpt_MB"]) if row["ckpt_MB"] else "-",
                row["peak_gb"], row["s_per_epoch"], row["train_min"]))

    json.dump(res, open(os.path.join(ROOT, "outputs", "efficiency.json"), "w"), indent=2)
    print("\nsaved outputs/efficiency.json")


if __name__ == "__main__":
    main()
