"""Turn a ``lingbot_ff/train.py`` checkpoint into a directory LingBot's ``generate.py`` loads as
``--ckpt_dir`` (a single ``model.safetensors`` at the root, as the 1.3B Hugging Face layout).

Usage: python -m lingbot_ff.export outputs/cvpr27/train_lingbot/ff/step_00300.pt <out_dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    sd = torch.load(src, map_location="cpu")["generator"]
    dst.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(dst / "model.safetensors"))
    print(f"wrote {dst / 'model.safetensors'} ({len(sd)} tensors)")


if __name__ == "__main__":
    main()
