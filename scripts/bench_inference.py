"""E7 inference latency benchmark (GPU).

Measures caption generation latency for the base BLIP, full FT, LoRA ABCD and
linear probe checkpoints on UCM test images (256x256, beam 3 and beam 1).
Run when the GPU is idle:
  python scripts/bench_inference.py --limit 100
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data.rsicd import CaptionDataset  # noqa: E402
from transformers import BlipForConditionalGeneration, BlipProcessor  # noqa: E402

RUNS = os.path.join(ROOT, "outputs", "runs")
TARGETS = [
    ("zero-shot", None, None),
    ("full", None, os.path.join(RUNS, "ucm_full_s42")),
    ("lora_ABCD", os.path.join(RUNS, "ucm_lora_ABCD_lr1e-3"), None),
    ("lora_merged", os.path.join(RUNS, "ucm_lora_ABCD_lr1e-3"), None),
    ("linear", None, os.path.join(RUNS, "ucm_linear_s42")),
]


def load_model(lora_dir, model_dir, merge=False):
    base = os.path.join(ROOT, "models", "blip-image-captioning-base")
    processor = BlipProcessor.from_pretrained(model_dir or base)
    processor.image_processor.size = {"height": 256, "width": 256}
    model = BlipForConditionalGeneration.from_pretrained(model_dir or base)
    if lora_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_dir)
        if merge:
            model = model.merge_and_unload()
    return processor, model.cuda().eval()


def bench(processor, model, loader, beams, max_new_tokens=30):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    n = 0
    with torch.no_grad():
        for batch in loader:
            inputs = processor(images=batch["images"], return_tensors="pt").to("cuda")
            out = model.generate(pixel_values=inputs["pixel_values"], max_new_tokens=max_new_tokens, num_beams=beams)
            n += out.size(0)
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    return {"n": n, "beams": beams, "seconds": round(dt, 2), "ms_per_image": round(dt / n * 1000, 1),
            "img_per_s": round(n / dt, 2), "peak_gb": round(peak, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    recs = json.load(open(os.path.join(ROOT, "data", "processed", "ucm", "test.json"), encoding="utf-8"))
    if args.limit:
        recs = recs[: args.limit]
    ds = CaptionDataset(recs, image_dir=os.path.join(ROOT, "data", "processed", "ucm", "images"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=lambda b: {"images": [x["image"] for x in b], "image_ids": [x["image_id"] for x in b]})

    res = {}
    for name, lora_dir, model_dir in TARGETS:
        processor, model = load_model(lora_dir, model_dir, merge=(name == "lora_merged"))
        r1 = bench(processor, model, loader, beams=3)
        r2 = bench(processor, model, loader, beams=1)
        res[name] = {"beam3": r1, "beam1": r2}
        print("%-12s beam3 %.1f ms/img (%.1f img/s, %.2f GB) | beam1 %.1f ms/img (%.1f img/s)"
              % (name, r1["ms_per_image"], r1["img_per_s"], r1["peak_gb"], r2["ms_per_image"], r2["img_per_s"]), flush=True)
        del model
        torch.cuda.empty_cache()

    json.dump(res, open(os.path.join(ROOT, "outputs", "inference_bench.json"), "w"), indent=2)
    print("saved outputs/inference_bench.json")


if __name__ == "__main__":
    main()
