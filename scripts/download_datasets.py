"""Download RSICD / UCM-Captions / Sydney-Captions from the HF mirror into data/hf/."""
import os
import sys
import time
from huggingface_hub import snapshot_download

DATASETS = [
    ("arampacha/rsicd", "rsicd", ["data/*.parquet", "dataset_infos.json"]),
    ("caglarmert/UCM-captions", "ucm", ["data/*.parquet"]),
    ("isaaccorley/Sydney-Captions", "sydney", ["Sydney_captions.zip"]),
]


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "data/hf"
    for repo_id, folder, patterns in DATASETS:
        target = os.path.join(base, folder)
        os.makedirs(target, exist_ok=True)
        t0 = time.time()
        snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=target, allow_patterns=patterns)
        print("downloaded %s in %.1fs" % (repo_id, time.time() - t0))


if __name__ == "__main__":
    main()
