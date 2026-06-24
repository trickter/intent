from __future__ import annotations

import argparse
import json
import platform
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Python, package, and accelerator support.")
    parser.add_argument("--require-xpu", action="store_true", help="Fail when Intel XPU is unavailable.")
    args = parser.parse_args()

    try:
        import accelerate
        import datasets
        import peft
        import sklearn
        import torch
        import transformers
    except ImportError as exc:
        print(f"Missing dependency: {exc}", file=sys.stderr)
        print("Run: powershell -ExecutionPolicy Bypass -File .\\setup_env.ps1", file=sys.stderr)
        return 2

    xpu_available = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "accelerate": accelerate.__version__,
        "scikit_learn": sklearn.__version__,
        "xpu_available": xpu_available,
        "xpu_device": torch.xpu.get_device_name(0) if xpu_available else None,
        "cuda_available": torch.cuda.is_available(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.require_xpu and not xpu_available:
        print(
            "Intel XPU is unavailable. Update the Intel graphics driver, confirm the XPU PyTorch "
            "wheel is installed, then rerun this check.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

