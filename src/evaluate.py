"""Evaluate a BLIP captioner (base or LoRA adapter) on a processed caption split."""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data.rsicd import CaptionDataset
from metrics.ref_metrics import score_captions
from transformers import BlipForConditionalGeneration, BlipProcessor


def collate(processor):
    def fn(batch):
        return {
            "images": [b["image"] for b in batch],
            "image_ids": [b["image_id"] for b in batch],
            "captions": [b["captions"] for b in batch],
        }

    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["rsicd", "ucm", "sydney"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--lora", default=None, help="path to saved LoRA adapter dir")
    ap.add_argument("--model_dir", default=None, help="path to a saved full fine-tuned model dir")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_beams", type=int, default=3)
    ap.add_argument("--max_new_tokens", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--with_java_metrics", action="store_true")
    args = ap.parse_args()

    model_dir = args.model_dir or os.path.join(ROOT, "models", "blip-image-captioning-base")
    processor = BlipProcessor.from_pretrained(model_dir)
    processor.image_processor.size = {"height": args.image_size, "width": args.image_size}
    model = BlipForConditionalGeneration.from_pretrained(model_dir)
    if args.lora and not args.model_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    recs = json.load(open(os.path.join(ROOT, "data", "processed", args.data, "%s.json" % args.split), encoding="utf-8"))
    if args.limit:
        recs = recs[: args.limit]
    ds = CaptionDataset(recs, image_dir=os.path.join(ROOT, "data", "processed", args.data, "images"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate(processor))

    preds = {}
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            inputs = processor(images=batch["images"], return_tensors="pt").to(device)
            out = model.generate(
                pixel_values=inputs["pixel_values"],
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
            )
            texts = processor.batch_decode(out, skip_special_tokens=True)
            for iid, txt in zip(batch["image_ids"], texts):
                preds[iid] = txt.strip()
    elapsed = time.time() - t0
    print("generated %d captions in %.1fs (%.1f img/s)" % (len(preds), elapsed, len(preds) / max(elapsed, 1e-6)))

    refs = {r["image_id"]: r["captions"] for r in recs}
    hyps = {k: [v] for k, v in preds.items()}
    scores = score_captions(hyps, refs, with_java_metrics=args.with_java_metrics)
    print(json.dumps(scores, indent=1))

    out_path = args.out or os.path.join(ROOT, "outputs", "eval_%s_%s%s.json" % (args.data, args.split, "_lora" if args.lora else "_base"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"scores": scores, "predictions": preds, "args": vars(args)}, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
