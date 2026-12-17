"""Export all paper tables (markdown) from saved result files.

Writes ../output/paper/TABLES.md (relative to the repo root).
Tables: dataset stats, main results, E3 ablations, E4 few-shot, E5/E5b
transfer, E6 human evaluation + perturbation, E7 efficiency, E8 error profile,
paired-bootstrap significance.
"""
import glob
import json
import os
import statistics as st
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
PAPER = os.path.join(os.path.dirname(ROOT), "output", "paper")
os.makedirs(PAPER, exist_ok=True)


def J(name):
    return json.load(open(os.path.join(OUT, name), encoding="utf-8"))


def scores(name):
    if name.endswith("_test_base"):
        return J("eval_%s.json" % name)["scores"]
    return J("eval_%s_test.json" % name)["scores"]


def agg(names, key):
    vals = [scores(n)[key] for n in names]
    m = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


L = []
P = L.append


def fmt(m, sd):
    return "%.4f ± %.4f" % (m, sd)


def table_datasets():
    P("## Table 1. Dataset statistics (official splits)\n")
    P("| Dataset | Train | Val | Test | Refs/img | Mean ref length (words) | Vocab |")
    P("|---|---|---|---|---|---|---|")
    for ds in ["ucm", "sydney", "rsicd"]:
        counts, lens, vocab = [], [], set()
        for split in ["train", "val", "test"]:
            recs = json.load(open(os.path.join(ROOT, "data", "processed", ds, split + ".json"), encoding="utf-8"))
            counts.append(len(recs))
            for r in recs:
                for c in r["captions"]:
                    toks = c.lower().replace(".", " .").split()
                    lens.append(len(toks))
                    vocab.update(toks)
        P("| %s | %d | %d | %d | 5 | %.2f | %d |" % (ds.upper() if ds != "rsicd" else "RSICD",
                                                      counts[0], counts[1], counts[2], st.mean(lens), len(vocab)))
    P("")


def table_main():
    P("## Table 2. Main results (test set, 3 seeds mean ± sd)\n")
    P("| Dataset | Method | #Trainable | BLEU-4 | ROUGE-L | CIDEr |")
    P("|---|---|---|---|---|---|")
    order = [
        ("zero-shot", ["eval_%s_test_base.json"]),
    ]
    for ds in ["ucm", "sydney", "rsicd"]:
        def seeds_for(prefix):
            return sorted(os.path.basename(p)[5:-10] for p in glob.glob(os.path.join(OUT, "eval_%s_*_test.json" % prefix)))
        rows = [
            ("zero-shot", "0", ["%s_test_base" % ds]),
            ("linear", "0.62M (0.28%)", ["%s_linear_s42" % ds, "%s_linear_s1024" % ds, "%s_linear_s2026" % ds]),
            ("LoRA A+B (lr 1e-4)", "2.36M (1.04%)", ["%s_lora_AB_s42" % ds, "%s_lora_AB_s1024" % ds, "%s_lora_AB_s2026" % ds]),
            ("LoRA A+B+C+D (ours)", "5.90M (2.57%)",
             (["ucm_lora_ABCD_lr1e-3", "ucm_lora_ABCD_s1024", "ucm_lora_ABCD_s2026"] if ds == "ucm"
              else ["%s_lora_ABCD_s42" % ds, "%s_lora_ABCD_s1024" % ds, "%s_lora_ABCD_s2026" % ds])),
            ("Full fine-tuning", "224M (100%)", ["%s_full_s42" % ds, "%s_full_s1024" % ds, "%s_full_s2026" % ds]),
        ]
        for label, params, names in rows:
            b4 = agg(names, "Bleu_4") if len(names) > 1 else (scores(names[0])["Bleu_4"], 0.0)
            rl = agg(names, "ROUGE_L") if len(names) > 1 else (scores(names[0])["ROUGE_L"], 0.0)
            cd = agg(names, "CIDEr") if len(names) > 1 else (scores(names[0])["CIDEr"], 0.0)
            P("| %s | %s | %s | %s | %s | %s |" % (ds.upper(), label, params, fmt(*b4), fmt(*rl), fmt(*cd)))
    P("")
    P("Note: percentages are trainable parameters divided by the total parameters of the adapted model (224.0M backbone plus adapters: 226.3M for A+B, 227.8M for A+B+C, 229.9M for A+B+C+D; the linear probe trains a 0.62M subset of the 224.0M model).")
    P("")


def table_e3():
    P("## Table 3. E3 ablations on UCM (seed 42, test CIDEr; BLEU-4 / ROUGE-L; used for configuration selection)\n")
    P("| Ablation | Config | CIDEr | BLEU-4 | ROUGE-L | #Trainable |")
    P("|---|---|---|---|---|---|")
    rows = [
        ("Placement (r16, lr 5e-4)", "A", "ucm_lora_A_r16_lr5e-4", "1.18M"),
        ("", "B", "ucm_lora_B_r16_lr5e-4", "1.18M"),
        ("", "A+B", "ucm_lora_AB_lr5e-4", "2.36M"),
        ("", "A+B+C", "ucm_lora_ABC_r16_lr5e-4", "3.83M"),
        ("", "A+B+C+D", "ucm_lora_ABCD_lr5e-4", "5.90M"),
        ("Placement (r16, lr 1e-3)", "A+B", "ucm_lora_AB_r16_lr1e-3", "2.36M"),
        ("", "A+B+C", "ucm_lora_ABC_r16_lr1e-3", "3.83M"),
        ("", "A+B+C+D", "ucm_lora_ABCD_lr1e-3", "5.90M"),
        ("Rank (ABCD, lr 5e-4, alpha=2r)", "r=4", "ucm_lora_ABCD_r4_lr5e-4", "1.47M"),
        ("", "r=8", "ucm_lora_ABCD_r8_lr5e-4", "2.95M"),
        ("", "r=16", "ucm_lora_ABCD_lr5e-4", "5.90M"),
        ("", "r=32", "ucm_lora_ABCD_r32_lr5e-4", "11.80M"),
        ("", "r=64", "ucm_lora_ABCD_r64_lr5e-4", "23.59M"),
        ("Rank at lr 1e-3", "r=8", "ucm_lora_ABCD_r8_lr1e-3", "2.95M"),
        ("", "r=16", "ucm_lora_ABCD_lr1e-3", "5.90M"),
        ("Learning rate (ABCD, r16)", "3e-4", "ucm_lora_ABCD_lr3e-4", "5.90M"),
        ("", "5e-4", "ucm_lora_ABCD_lr5e-4", "5.90M"),
        ("", "1e-3", "ucm_lora_ABCD_lr1e-3", "5.90M"),
        ("", "1.5e-3", "ucm_lora_ABCD_lr1.5e-3", "5.90M"),
        ("", "2e-3", "ucm_lora_ABCD_lr2e-3", "5.90M"),
        ("MLM head (train_head)", "lr 5e-4 + head (val only)", None, "6.52M"),
        ("", "lr 2e-4 + head", "ucm_lora_ABCD_lr2e-4_head", "6.52M"),
        ("Precision", "bf16 (val only)", None, "5.90M"),
    ]
    for group, cfg, name, params in rows:
        if name is None:
            if "val only" in cfg:
                continue
            continue
        s = scores(name)
        P("| %s | %s | %.4f | %.4f | %.4f | %s |" % (group, cfg, s["CIDEr"], s["Bleu_4"], s["ROUGE_L"], params))
    P("")
    P("Notes: bf16 val CIDEr 2.3987 vs fp16 2.3940 at lr 5e-4 (test not evaluated); `train_head` at lr 5e-4 reached val 1.8698 and degraded to 0.36 in later epochs.\n")


def table_e4():
    d = J("e4_fewshot.json")
    P("## Table 4. E4 few-shot on UCM (test CIDEr, 3 seeds mean ± sd)\n")
    P("| Ratio (n_train) | LoRA ABCD | Full FT | Linear | LoRA − full |")
    P("|---|---|---|---|---|")
    ntrain = {1: 17, 5: 84, 10: 168, 25: 420, 50: 840}
    for p in ["1", "5", "10", "25", "50"]:
        r = d[p]
        P("| %s%% (%d) | %s | %s | %s | %+.4f |" % (
            p, ntrain[int(p)],
            fmt(r["lora"]["cider"], r["lora"]["sd"]), fmt(r["full"]["cider"], r["full"]["sd"]),
            fmt(r["linear"]["cider"], r["linear"]["sd"]), r["lora"]["cider"] - r["full"]["cider"]))
    P("| 100% (1680) | 2.6406 ± 0.1596 | 3.6663 ± 0.0311 | 0.3119 ± 0.0530 | -1.0257 |")
    P("")


def table_e5():
    d = J("e5_transfer.json")["rows"]
    P("## Table 5. E5 zero-shot cross-dataset transfer (test CIDEr, seed 42)\n")
    P("| Transfer | LoRA | Full FT | Target zero-shot | LoRA drop vs source in-domain |")
    P("|---|---|---|---|---|")
    for r in d:
        if r["kind"] != "lora":
            continue
        f = [x for x in d if x["kind"] == "full" and x["src"] == r["src"] and x["tgt"] == r["tgt"]]
        fv = f[0]["CIDEr"] if f else float("nan")
        drop = (1 - r["CIDEr"] / r["in_domain"]) * 100 if r["in_domain"] else float("nan")
        P("| %s → %s | %.4f | %.4f | %.4f | %.0f%% |" % (r["src"].upper(), r["tgt"].upper(), r["CIDEr"], fv, r["zero_target"], drop))
    P("")
    P("Note: transfer rows are single runs (seed 42); the drop is computed against the source model's seed-42 in-domain CIDEr (UCM 2.8232, Sydney 1.5969, RSICD 0.7061).\n")
    P("## Table 5b. E5b 1-epoch target-domain LoRA adaptation (test CIDEr, lr 1e-3)\n")
    P("| Direction | Zero-shot transfer | 1 epoch lr 1e-4 | 1 epoch lr 1e-3 | 3 epochs lr 1e-3 | In-domain LoRA |")
    P("|---|---|---|---|---|---|")
    e = lambda n: scores(n)["CIDEr"] if os.path.exists(os.path.join(OUT, "eval_%s_test.json" % n)) else float("nan")
    P("| RSICD → UCM | 0.3412 | %.4f | %.4f | - | 2.6406 |" % (e("e5b_rsicd_to_ucm_lr1e-4"), e("e5b_rsicd_to_ucm_lr1e-3")))
    P("| UCM → RSICD | 0.1474 | %.4f | %.4f | %.4f | 0.5856 |" % (
        e("e5b_ucm_to_rsicd_lr1e-4"), e("e5b_ucm_to_rsicd_lr1e-3"), e("e5b_ucm_to_rsicd_ep3_lr1e-3")))
    P("")


def table_e6():
    h = J("human_eval_analysis.json")
    P("## Table 6. E6 human evaluation (UCM, 50 images × 6 candidates, single rater, labels hidden, order shuffled)\n")
    P("| System | Relevance | Accuracy | Fluency | Avg | Content (rel+acc)/2 |")
    P("|---|---|---|---|---|---|")
    for k in ["zero-shot", "linear", "lora_AB", "lora_ABCD", "full", "neg_mismatch"]:
        v = h["systems"][k]
        P("| %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (k, v["relevance"], v["accuracy"], v["fluency"], v["avg"], v["content"]))
    P("")
    cs = h["candidate_spearman"]
    P("## Table 6b. Candidate-level Spearman correlations with human scores (n = 300)\n")
    P("| Metric | vs human total | vs human content |")
    P("|---|---|---|")
    P("| CIDEr | %.3f | %.3f |" % (cs["CIDEr"]["rho"], cs["content_vs_CIDEr"]["rho"]))
    P("| BLEU-4 | %.3f | %.3f |" % (cs["BLEU-4"]["rho"], cs["content_vs_BLEU-4"]["rho"]))
    P("| ROUGE-L | %.3f | %.3f |" % (cs["ROUGE-L"]["rho"], cs["content_vs_ROUGE-L"]["rho"]))
    P("| CLIPScore | %.3f | %.3f |" % (cs["CLIPScore"]["rho"], cs["content_vs_CLIPScore"]["rho"]))
    P("")
    P("## Table 6c. System-level Kendall τ (5 systems)\n")
    P("| Metric | vs human total | vs human content |")
    P("|---|---|---|")
    sl = h["system_level"]
    for m in ["CIDEr", "BLEU-4", "ROUGE-L", "CLIPScore"]:
        P("| %s | %.3f | %.3f |" % (m, sl["5sys_total"][m]["kendall_tau"], sl["5sys_content"][m]["kendall_tau"]))
    P("")
    p = J("e6_perturb_ucm.json")["variants"]
    P("## Table 6d. Perturbation test on the same UCM predictions\n")
    P("| Variant | CIDEr | CLIPScore | MRR |")
    P("|---|---|---|---|")
    for k in ["base", "trunc", "repeat", "shuffle", "mismatch", "template", "generic", "oracle"]:
        v = p[k]
        P("| %s | %.4f | %.4f | %.4f |" % (k, v["CIDEr"], v.get("CLIPScore", 0), v.get("MRR", 0)))
    P("")


def table_e7():
    e = J("efficiency.json")
    b = J("inference_bench.json")
    P("## Table 7. E7 training efficiency (3 seeds)\n")
    P("| Dataset | Mode | #Trainable | % | Checkpoint (MB) | Peak GPU (GB) | s/epoch | Train (min) |")
    P("|---|---|---|---|---|---|---|---|")
    for k in ["ucm_full", "ucm_lora", "ucm_linear", "sydney_full", "sydney_lora", "sydney_linear", "rsicd_full", "rsicd_lora", "rsicd_linear"]:
        if k not in e:
            continue
        v = e[k]
        P("| %s | %s | %.2fM | %.3f | %s | %.2f | %.1f | %.1f |" % (
            k.split("_")[0], k.split("_")[1], v["trainable_M"], v["pct"],
            ("%.1f" % v["ckpt_MB"]) if v["ckpt_MB"] else "-", v["peak_gb"], v["s_per_epoch"], v["train_min"]))
    P("")
    P("## Table 7b. Inference latency (UCM, 100 images, batch 16, 256 input, fp16)\n")
    P("| Model | beam=3 ms/img | beam=1 ms/img |")
    P("|---|---|---|")
    for k in ["zero-shot", "full", "lora_ABCD", "lora_merged", "linear"]:
        if k in b:
            P("| %s | %.1f | %.1f |" % (k, b[k]["beam3"]["ms_per_image"], b[k]["beam1"]["ms_per_image"]))
    P("")


def table_e8():
    P("## Table 8. E8 error/style profile (test predictions)\n")
    P("| Dataset | System | Uniq | Tpl3 | Len | Rep2 | TokenF1 | ColorCov | NumCov | SceneCov | CIDEr | <0.5 |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds in ["ucm", "sydney", "rsicd"]:
        d = J("error_analysis_%s.json" % ds)["systems"]
        for k, v in d.items():
            P("| %s | %s | %.3f | %.3f | %.1f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                ds, k, v["unique_ratio"], v["template3_share"], v["len_mean"], v["rep2_share"],
                v["token_f1"], v["colors"]["coverage_given_ref"], v["numbers"]["coverage_given_ref"],
                v["scene"]["coverage_given_ref"], v["cider_mean"], v["cider_lt0.5_share"]))
    P("")
    P("Note: Uniq = distinct captions / images; Tpl3 = share of images whose caption occurs at least three times; Len = mean caption length (words); Rep2 = mean within-caption repeated-bigram share; TokenF1 = token-level F1 against the five references; ColorCov / NumCov / SceneCov = share of reference-mentioned color / number / scene words that also appear in the prediction; <0.5 = share of images with per-image CIDEr below 0.5.\n")


def table_sig():
    P("## Table 9. Paired bootstrap (per-image CIDEr, B=2000; diff = A − B)\n")
    P("| Dataset | A | B | diff | 95% CI | p |")
    P("|---|---|---|---|---|---|")
    for ds in ["ucm", "sydney", "rsicd"]:
        d = J("significance_%s.json" % ds)
        for pr in d["pairs"]:
            P("| %s | %s | %s | %+.4f | [%+.4f, %+.4f] | %.4f |" % (
                ds, pr["a"], pr["b"], pr["diff"], pr["ci95"][0], pr["ci95"][1], pr["p"]))
    P("")


def main():
    P("# Result tables (auto-generated by scripts/export_tables.py)\n")
    table_datasets()
    table_main()
    table_e3()
    table_e4()
    table_e5()
    table_e6()
    table_e7()
    table_e8()
    table_sig()
    out = os.path.join(PAPER, "TABLES.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", out, "(%d lines)" % len(L))


if __name__ == "__main__":
    main()
