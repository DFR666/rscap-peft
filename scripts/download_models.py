"""Download backbone weights into models/ using huggingface_hub (works with HF_ENDPOINT mirror)."""
import os
import sys
import time
from huggingface_hub import snapshot_download

REPOS = [
    ("Salesforce/blip-image-captioning-base", "blip-image-captioning-base", "pytorch_model.bin"),
    ("openai/clip-vit-base-patch32", "clip-vit-base-patch32", "pytorch_model.bin"),
]

# skip redundant formats; keep the pytorch weight file and configs
IGNORE = ["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.ckpt", "*.pth"]


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "models"
    os.makedirs(base, exist_ok=True)
    for repo_id, folder, weight in REPOS:
        target = os.path.join(base, folder)
        if os.path.isfile(os.path.join(target, weight)):
            print("skip existing", repo_id)
            continue
        t0 = time.time()
        snapshot_download(repo_id=repo_id, local_dir=target, ignore_patterns=IGNORE)
        print("downloaded %s in %.1fs" % (repo_id, time.time() - t0))


if __name__ == "__main__":
    main()
