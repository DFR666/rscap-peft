"""E5b: light target-domain adaptation of a source LoRA adapter (1 epoch).

Continues training an existing LoRA adapter (ABCD, r16) on the target
dataset's training split for one epoch with a small constant lr, saves the
adapted adapter, then evaluates it on the target test split with the same
evaluate.py protocol (beam=3).

Usage:
  python scripts/e5b_adapt.py --src_lora outputs/runs/rsicd_lora_ABCD_s42 \
      --target ucm --lr 1e-4 --epochs 1 --run_name e5b_rsicd_to_ucm
"""
import argparse
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data.rsicd import BlipCollator, CaptionDataset  # noqa: E402
from transformers import BlipForConditionalGeneration, BlipProcessor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_lora", required=True)
    ap.add_argument("--target", required=True, choices=["rsicd", "ucm", "sydney"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_name", required=True)
    args = ap.parse_args()

    from peft import PeftModel

    torch.manual_seed(args.seed)
    base = os.path.join(ROOT, "models", "blip-image-captioning-base")
    processor = BlipProcessor.from_pretrained(base)
    processor.image_processor.size = {"height": args.image_size, "width": args.image_size}
    model = BlipForConditionalGeneration.from_pretrained(base)
    model = PeftModel.from_pretrained(model, os.path.join(ROOT, args.src_lora), is_trainable=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    recs = json.load(open(os.path.join(ROOT, "data", "processed", args.target, "train.json"), encoding="utf-8"))
    image_dir = os.path.join(ROOT, "data", "processed", args.target, "images")
    loader = DataLoader(
        CaptionDataset(recs, image_dir=image_dir), batch_size=args.batch_size, shuffle=True,
        collate_fn=BlipCollator(processor, max_length=args.max_len, training=True, seed=args.seed),
        drop_last=len(recs) > args.batch_size,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    scaler = torch.amp.GradScaler("cuda")

    out_dir = os.path.join(ROOT, "outputs", "runs", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"), indent=2)

    model.train()
    t0 = time.time()
    running = 0.0
    n = 0
    opt.zero_grad()
    for step, batch in enumerate(loader):
        batch.pop("image_ids")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = model(**batch).loss / args.grad_accum
        scaler.scale(loss).backward()
        running += loss.item() * args.grad_accum
        n += 1
        if (step + 1) % args.grad_accum == 0:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
    if len(loader) % args.grad_accum != 0:
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
    print("%s: %d steps, mean loss %.4f, %.1fs" % (args.run_name, n, running / max(1, n), time.time() - t0), flush=True)

    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    json.dump({"epochs": args.epochs, "lr": args.lr, "target": args.target, "src_lora": args.src_lora},
              open(os.path.join(out_dir, "adapt_info.json"), "w"), indent=2)
    print("saved", out_dir)


if __name__ == "__main__":
    main()
