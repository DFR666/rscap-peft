"""Probe whether later epochs of RSICD full FT improve test CIDEr.

Starts from the saved best-val checkpoint of rsicd_full_s42 (epoch 6) and
continues training to epoch 14 with the same cosine schedule, evaluating
val (greedy) and test (beam=3) after every epoch.
"""
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from transformers import BlipForConditionalGeneration, BlipProcessor, get_cosine_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data.rsicd import BlipCollator, CaptionDataset
from metrics.ref_metrics import score_captions
from train import evaluate_val, set_seed

OUT = os.path.join(ROOT, "outputs", "probe_rsicd_s42")


def gen_test(model, processor, recs, image_dir, device, batch_size=16, num_beams=3, max_new_tokens=30):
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
            out = model.generate(pixel_values=inputs["pixel_values"], max_new_tokens=max_new_tokens, num_beams=num_beams)
            for iid, txt in zip(batch["image_ids"], processor.batch_decode(out, skip_special_tokens=True)):
                preds[iid] = txt.strip()
    refs = {r["image_id"]: r["captions"] for r in recs}
    return score_captions({k: [v] for k, v in preds.items()}, refs, with_java_metrics=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    src = os.path.join(ROOT, "outputs", "runs", "rsicd_full_s42")
    args = json.load(open(os.path.join(src, "args.json")))
    set_seed(args["seed"])
    device = "cuda"

    processor = BlipProcessor.from_pretrained(src)
    processor.image_processor.size = {"height": 256, "width": 256}
    model = BlipForConditionalGeneration.from_pretrained(src).to(device)

    image_dir = os.path.join(ROOT, "data", "processed", "rsicd", "images")
    train_recs = json.load(open(os.path.join(ROOT, "data", "processed", "rsicd", "train.json"), encoding="utf-8"))
    val_recs = json.load(open(os.path.join(ROOT, "data", "processed", "rsicd", "val.json"), encoding="utf-8"))
    test_recs = json.load(open(os.path.join(ROOT, "data", "processed", "rsicd", "test.json"), encoding="utf-8"))

    train_loader = DataLoader(
        CaptionDataset(train_recs, image_dir=image_dir),
        batch_size=args["batch_size"],
        shuffle=True,
        collate_fn=BlipCollator(processor, max_length=args["max_len"], training=True, seed=args["seed"] + 7),
        drop_last=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args["lr"], weight_decay=args["weight_decay"])
    steps_per_epoch = math.ceil(len(train_loader) / args["grad_accum"])
    total_steps = steps_per_epoch * args["epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * args["warmup_ratio"]), total_steps)
    # fast-forward the scheduler to the checkpoint epoch (epoch 6 -> 7 epochs consumed)
    for _ in range(steps_per_epoch * 7):
        sched.step()
    scaler = torch.amp.GradScaler("cuda")
    params = [p for p in model.parameters() if p.requires_grad]

    log_path = os.path.join(OUT, "probe_log.jsonl")
    for epoch in range(7, 15):
        model.train()
        t0 = time.time()
        running, n = 0.0, 0
        opt.zero_grad()
        for step, batch in enumerate(train_loader):
            batch.pop("image_ids")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss / args["grad_accum"]
            scaler.scale(loss).backward()
            running += loss.item() * args["grad_accum"]
            n += 1
            if (step + 1) % args["grad_accum"] == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
        train_loss = running / max(n, 1)
        vs = evaluate_val(model, processor, val_recs, image_dir, device, max_new_tokens=30)
        ts = gen_test(model, processor, test_recs, image_dir, device)
        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "lr": sched.get_last_lr()[0],
            "val_CIDEr": round(vs["CIDEr"], 4),
            "val_Bleu_4": round(vs["Bleu_4"], 4),
            "test_CIDEr": round(ts["CIDEr"], 4),
            "test_Bleu_4": round(ts["Bleu_4"], 4),
            "test_ROUGE_L": round(ts["ROUGE_L"], 4),
            "time_s": round(time.time() - t0, 1),
        }
        print(json.dumps(rec))
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        model.save_pretrained(os.path.join(OUT, "ep%d" % epoch))
        processor.save_pretrained(os.path.join(OUT, "ep%d" % epoch))
        # keep only the latest probe checkpoint to limit disk usage
        prev = os.path.join(OUT, "ep%d" % (epoch - 1))
        if os.path.isdir(prev):
            import shutil
            shutil.rmtree(prev, ignore_errors=True)


if __name__ == "__main__":
    main()
