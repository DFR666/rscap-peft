"""Compute reference-free metrics (CLIPScore, ReconRet) for prediction files.

Usage:
  python scripts/compute_ref_free.py --data ucm \
      --preds outputs/eval_ucm_full_s42_test.json outputs/eval_ucm_lora_ABCD_lr5e-4_test.json

Each prediction file is the json written by src/evaluate.py (contains
"predictions": {image_id: caption}).  Results go to outputs/reffree/<name>.json.
"""
import argparse
import json
import os
import sys
import time

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metrics.ref_free import CLIPScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["rsicd", "ucm", "sydney"])
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "outputs", "reffree"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    recs = json.load(open(os.path.join(ROOT, "data", "processed", args.data, "test.json"), encoding="utf-8"))
    image_dir = os.path.join(ROOT, "data", "processed", args.data, "images")
    ids = [r["image_id"] for r in recs]
    images = [Image.open(os.path.join(image_dir, r["filename"])).convert("RGB") for r in recs]

    scorer = CLIPScorer(os.path.join(ROOT, "models", "clip-vit-base-patch32"), device=args.device)
    # image features are shared across systems
    t0 = time.time()
    img_feats = scorer.image_features(images)
    print("image features: %d in %.1fs" % (len(images), time.time() - t0), flush=True)

    rows = []
    for p in args.preds:
        base = os.path.basename(p)
        name = base[5:-5] if base.startswith("eval_") else base[:-5]
        if name.endswith("_test"):
            name = name[:-5]
        d = json.load(open(p, encoding="utf-8"))
        preds = d["predictions"]
        caps = [preds[i] for i in ids]
        txt_feats = scorer.text_features(caps)
        cos = (img_feats * txt_feats).sum(dim=-1)
        clip = (2.5 * cos.clamp(min=0)).tolist()
        # retrieval: caption i should retrieve image i from the test gallery
        sim = txt_feats @ img_feats.t()
        n = sim.size(0)
        ranks = []
        for i in range(n):
            order = sim[i].argsort(descending=True)
            ranks.append(int((order == i).nonzero(as_tuple=True)[0].item()) + 1)
        rec = {
            "name": name,
            "data": args.data,
            "n": n,
            "clipscore": sum(clip) / n,
            "mrr": sum(1.0 / r for r in ranks) / n,
            "r@1": sum(1 for r in ranks if r <= 1) / n,
            "r@5": sum(1 for r in ranks if r <= 5) / n,
            "r@10": sum(1 for r in ranks if r <= 10) / n,
            "per_image_clipscore": [round(x, 5) for x in clip],
            "per_image_rank": ranks,
        }
        out = os.path.join(args.out_dir, f"{args.data}_{name}.json")
        json.dump(rec, open(out, "w", encoding="utf-8"))
        rows.append(rec)
        print("%-36s CLIPScore %.4f  MRR %.4f  R@1 %.3f  R@5 %.3f  R@10 %.3f" % (
            name, rec["clipscore"], rec["mrr"], rec["r@1"], rec["r@5"], rec["r@10"]), flush=True)


if __name__ == "__main__":
    main()
