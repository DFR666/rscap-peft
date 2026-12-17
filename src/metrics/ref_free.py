"""Reference-free caption metrics: CLIPScore and a CLIP retrieval score.

Both rely on the local CLIP ViT-B/32 checkpoint (models/clip-vit-base-patch32).
Scores are computed per image and returned as lists aligned with the input order.
"""
import torch
from transformers import CLIPModel, CLIPProcessor


class CLIPScorer:
    def __init__(self, model_dir, device="cpu"):
        self.device = device
        self.model = CLIPModel.from_pretrained(model_dir).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_dir)

    @staticmethod
    def _as_tensor(out):
        # transformers 5.x returns a model output object whose pooler_output is the projected embedding
        return out.pooler_output if hasattr(out, "pooler_output") else out

    @torch.no_grad()
    def image_features(self, images, batch_size=16):
        feats = []
        for i in range(0, len(images), batch_size):
            batch = self.processor(images=images[i : i + batch_size], return_tensors="pt").to(self.device)
            out = self._as_tensor(self.model.get_image_features(**batch))
            feats.append(out / out.norm(dim=-1, keepdim=True))
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def text_features(self, texts, batch_size=32):
        feats = []
        for i in range(0, len(texts), batch_size):
            batch = self.processor(text=texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True).to(self.device)
            out = self._as_tensor(self.model.get_text_features(**batch))
            feats.append(out / out.norm(dim=-1, keepdim=True))
        return torch.cat(feats, dim=0)

    def clipscore(self, images, captions, batch_size=16):
        """CLIPScore (Hessel et al., 2021): 2.5 * max(cos(image, text), 0)."""
        img = self.image_features(images, batch_size=batch_size)
        txt = self.text_features(captions)
        cos = (img * txt).sum(dim=-1)
        return (2.5 * cos.clamp(min=0)).cpu().tolist()

    def retrieval(self, images, captions, batch_size=16):
        """ReconRet: rank the source image among the gallery using the caption.

        Returns dict with per-item reciprocal rank and the recall@k values.
        """
        img = self.image_features(images, batch_size=batch_size)
        txt = self.text_features(captions)
        sim = txt @ img.t()  # (n_cap, n_gallery)
        n = sim.size(0)
        ranks = []
        for i in range(n):
            order = torch.argsort(sim[i], descending=True)
            pos = int((order == i).nonzero(as_tuple=True)[0].item()) + 1
            ranks.append(pos)
        out = {"reciprocal_rank": [1.0 / r for r in ranks], "rank": ranks}
        for k in (1, 5, 10):
            out["recall@%d" % k] = sum(1 for r in ranks if r <= k) / n
        return out
