"""E0 smoke test: check CUDA, load BLIP-base + CLIP, print LoRA target candidates, run one forward pass."""
import os
import sys
import torch
from PIL import Image
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLIP_ID = "Salesforce/blip-image-captioning-base"
CLIP_ID = "openai/clip-vit-base-patch32"
_local_blip = os.path.join(ROOT, "models", "blip-image-captioning-base")
_local_clip = os.path.join(ROOT, "models", "clip-vit-base-patch32")
if os.path.isdir(_local_blip):
    BLIP_ID = _local_blip
if os.path.isdir(_local_clip):
    CLIP_ID = _local_clip


def main():
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print("vram free/total GB: %.2f / %.2f" % (free / 2**30, total / 2**30))
        print("capability:", torch.cuda.get_device_capability(0))

    processor = BlipProcessor.from_pretrained(BLIP_ID)
    model = BlipForConditionalGeneration.from_pretrained(BLIP_ID)
    n_params = sum(p.numel() for p in model.parameters())
    print("blip params (M): %.1f" % (n_params / 1e6))

    names = [n for n, _ in model.named_modules()]
    for key in ["self_attn", "cross_attn", "fc1", "fc2", "qkv", "attention", "visual"]:
        hits = [n for n in names if key in n]
        print("[%s] %d hits, e.g. %s" % (key, len(hits), hits[:3]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    img = Image.new("RGB", (256, 256), color=(120, 140, 110))
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=20, num_beams=3)
    print("generated:", processor.decode(out[0], skip_special_tokens=True))

    clip = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
    batch = clip_proc(text=["a green field"], images=img, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        score = clip(**batch).logits_per_image.item()
    print("clip score:", round(score, 4))
    print("smoke test ok")


if __name__ == "__main__":
    sys.exit(main())
