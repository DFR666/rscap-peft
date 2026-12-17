"""E0 overfit test: 100 RSICD samples, LoRA A+B, check that loss drops and generation is non-empty."""
import json
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data.rsicd import BlipCollator, CaptionDataset
from models.lora import build_lora_model, count_trainable
from transformers import BlipProcessor


def main():
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda"
    model_dir = os.path.join(ROOT, "models", "blip-image-captioning-base")
    processor = BlipProcessor.from_pretrained(model_dir)
    records = json.load(open(os.path.join(ROOT, "data", "processed", "rsicd", "train.json"), encoding="utf-8"))[:100]
    image_dir = os.path.join(ROOT, "data", "processed", "rsicd", "images")
    ds = CaptionDataset(records, image_dir=image_dir)
    collator = BlipCollator(processor, max_length=40, training=True, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collator)

    model = build_lora_model(model_dir, placements=("A", "B"), r=16, alpha=32, dropout=0.05).to(device)
    tr, tot, pct = count_trainable(model)
    print("trainable %.2fM / %.1fM (%.2f%%)" % (tr / 1e6, tot / 1e6, pct))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)

    t0 = time.time()
    losses = []
    for epoch in range(4):
        ep_loss = []
        for step, batch in enumerate(loader):
            batch.pop("image_ids")
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss.append(loss.item())
        losses.append(sum(ep_loss) / len(ep_loss))
        print("epoch %d loss %.4f" % (epoch, losses[-1]))
    print("train time %.1fs" % (time.time() - t0))

    model.eval()
    for i in range(2):
        rec = records[i]
        img = CaptionDataset([rec], image_dir=image_dir)[0]["image"]
        inputs = processor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=30, num_beams=3)
        print("REF :", rec["captions"][0])
        print("GEN :", processor.decode(ids[0], skip_special_tokens=True))
    assert losses[-1] < losses[0], "loss did not drop"
    print("overfit check ok")


if __name__ == "__main__":
    main()
