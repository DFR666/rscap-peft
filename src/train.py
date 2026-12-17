"""Train BLIP-base captioner on RSICD/UCM/Sydney with full fine-tuning or LoRA."""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader
from transformers import BlipForConditionalGeneration, BlipProcessor, get_cosine_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data.rsicd import BlipCollator, CaptionDataset
from metrics.ref_metrics import score_captions
from models.lora import build_lora_model, count_trainable


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_val(model, processor, recs, image_dir, device, batch_size=32, max_new_tokens=30):
    model.eval()
    preds = {}
    loader = DataLoader(
        CaptionDataset(recs, image_dir=image_dir),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: {"images": [x["image"] for x in b], "image_ids": [x["image_id"] for x in b]},
    )
    with torch.no_grad():
        for batch in loader:
            inputs = processor(images=batch["images"], return_tensors="pt").to(device)
            out = model.generate(pixel_values=inputs["pixel_values"], max_new_tokens=max_new_tokens, num_beams=1)
            for iid, txt in zip(batch["image_ids"], processor.batch_decode(out, skip_special_tokens=True)):
                preds[iid] = txt.strip()
    refs = {r["image_id"]: r["captions"] for r in recs}
    scores = score_captions({k: [v] for k, v in preds.items()}, refs, with_java_metrics=False)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["rsicd", "ucm", "sydney"])
    ap.add_argument("--mode", default="lora", choices=["full", "lora", "linear"])
    ap.add_argument("--placements", default="ABCD")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--train_head", action="store_true", help="LoRA mode: also unfreeze the MLM-head transform/LN/bias")
    ap.add_argument("--grad_checkpoint", action="store_true")
    ap.add_argument("--val_limit", type=int, default=0)
    ap.add_argument("--train_limit", type=int, default=0)
    ap.add_argument("--subset_ratio", type=float, default=1.0, help="fraction of train images to use (few-shot)")
    ap.add_argument("--subset_seed", type=int, default=0, help="sampling seed for subset_ratio (0 = use --seed)")
    ap.add_argument("--run_name", default=None)
    args = ap.parse_args()

    if args.lr <= 0:
        args.lr = {"full": 2e-5, "lora": 5e-4, "linear": 1e-4}[args.mode]
    run_name = args.run_name or "%s_%s_%s_s%d" % (args.data, args.mode, args.placements, args.seed)
    out_dir = os.path.join(ROOT, "outputs", "runs", run_name)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"), indent=1)

    set_seed(args.seed)
    device = "cuda"
    model_dir = os.path.join(ROOT, "models", "blip-image-captioning-base")
    processor = BlipProcessor.from_pretrained(model_dir)
    processor.image_processor.size = {"height": args.image_size, "width": args.image_size}

    train_recs = json.load(open(os.path.join(ROOT, "data", "processed", args.data, "train.json"), encoding="utf-8"))
    val_recs = json.load(open(os.path.join(ROOT, "data", "processed", args.data, "val.json"), encoding="utf-8"))
    if args.train_limit:
        train_recs = train_recs[: args.train_limit]
    if args.subset_ratio < 1.0:
        rng = random.Random(args.subset_seed or args.seed)
        k = max(1, int(round(len(train_recs) * args.subset_ratio)))
        idx = sorted(rng.sample(range(len(train_recs)), k))
        train_recs = [train_recs[i] for i in idx]
    if args.val_limit:
        val_recs = val_recs[: args.val_limit]
    image_dir = os.path.join(ROOT, "data", "processed", args.data, "images")

    if args.mode == "lora":
        placements = tuple(c for c in args.placements.upper() if c in "ABCD")
        model = build_lora_model(model_dir, placements=placements, r=args.r, alpha=args.alpha, dropout=args.dropout, train_head=args.train_head)
    else:
        model = BlipForConditionalGeneration.from_pretrained(model_dir)
        if args.mode == "linear":
            for n, p in model.named_parameters():
                p.requires_grad = n.startswith("lm_head") or n.startswith("text_decoder.cls")
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    model.to(device)
    tr, tot, pct = count_trainable(model)
    print("trainable %.2fM / %.1fM (%.2f%%)" % (tr / 1e6, tot / 1e6, pct))

    train_loader = DataLoader(
        CaptionDataset(train_recs, image_dir=image_dir),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=BlipCollator(processor, max_length=args.max_len, training=True, seed=args.seed),
        drop_last=len(train_recs) > args.batch_size,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * args.warmup_ratio), total_steps)
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda") if args.amp == "fp16" else None

    best_cider = -1.0
    best_epoch = -1
    bad = 0
    log_path = os.path.join(out_dir, "train_log.jsonl")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        n = 0
        opt.zero_grad()
        for step, batch in enumerate(train_loader):
            batch.pop("image_ids")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = model(**batch).loss / args.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += loss.item() * args.grad_accum
            n += 1
            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad()
                sched.step()
        train_loss = running / max(n, 1)
        val_scores = evaluate_val(model, processor, val_recs, image_dir, device, max_new_tokens=30)
        cider = val_scores["CIDEr"]
        peak = torch.cuda.max_memory_allocated() / 2**30
        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_CIDEr": round(cider, 4),
            "val_Bleu_4": round(val_scores["Bleu_4"], 4),
            "val_ROUGE_L": round(val_scores["ROUGE_L"], 4),
            "lr": sched.get_last_lr()[0],
            "time_s": round(time.time() - t0, 1),
            "peak_gb": round(peak, 2),
        }
        print(json.dumps(rec))
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if cider > best_cider:
            best_cider = cider
            best_epoch = epoch
            bad = 0
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop at epoch", epoch)
                break
    print("best val CIDEr %.4f at epoch %d -> %s" % (best_cider, best_epoch, out_dir))


if __name__ == "__main__":
    main()
