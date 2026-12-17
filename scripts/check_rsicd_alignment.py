"""Check whether RSICD test captions are aligned with their images using CLIP similarity."""
import json
import random
import statistics
import sys

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = "."


def _t(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out


def feats(model, proc, images, texts, batch=32):
    ie, te = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            b = proc(images=images[i:i + batch], return_tensors="pt")
            o = _t(model.get_image_features(**b))
            ie.append(o / o.norm(dim=-1, keepdim=True))
        for i in range(0, len(texts), batch):
            b = proc(text=texts[i:i + batch], return_tensors="pt", padding=True, truncation=True)
            o = _t(model.get_text_features(**b))
            te.append(o / o.norm(dim=-1, keepdim=True))
    return torch.cat(ie), torch.cat(te)


def main():
    model = CLIPModel.from_pretrained("models/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("models/clip-vit-base-patch32")
    random.seed(0)
    for sp in ["val", "test"]:
        recs = json.load(open("data/processed/rsicd/%s.json" % sp, encoding="utf-8"))
        recs = random.sample(recs, 120)
        imgs = [Image.open("data/processed/rsicd/images/" + r["filename"]).convert("RGB") for r in recs]
        caps = [r["captions"][0] for r in recs]
        ie, te = feats(model, proc, imgs, caps)
        same = (ie * te).sum(-1)
        # shuffled pairing baseline
        perm = torch.randperm(len(caps))
        shuf = (ie * te[perm]).sum(-1)
        # also try caption index 1..4 alignment
        print(sp, "same-image cos %.4f | shuffled cos %.4f | gap %.4f" % (
            same.mean().item(), shuf.mean().item(), same.mean().item() - shuf.mean().item()))
        # top-1 retrieval accuracy
        sim = ie @ te.T
        acc = (sim.argmax(1) == torch.arange(len(recs))).float().mean().item()
        print("   retrieval acc (120-way) %.3f" % acc)


if __name__ == "__main__":
    main()
