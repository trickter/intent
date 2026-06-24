from __future__ import annotations

import argparse
import os

# Xet can silently stall on some Windows/network combinations. Standard HTTP
# downloads are slower in ideal conditions but expose progress and resume well.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

from huggingface_hub import snapshot_download


def main() -> int:
    parser = argparse.ArgumentParser(description="Download model files with visible progress/resume.")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    args = parser.parse_args()
    path = snapshot_download(
        repo_id=args.model,
        allow_patterns=[
            "*.json",
            "*.jinja",
            "*.model",
            "*.txt",
            "*.safetensors",
        ],
        resume_download=True,
    )
    print(f"Model cache ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

