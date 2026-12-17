"""Build the ImgEdit vision tables on an A100."""

import hashlib
import os
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.tables import instruction


def build():
    freq = 1 / (10000 ** (torch.arange(0, 40, 2).float() / 40))
    angles = torch.outer(torch.arange(4096, device="cuda"), freq.cuda())
    yield "cos", angles.cos()
    yield "sin", angles.sin()
    x = torch.arange(1 << 19, device="cuda").float()
    yield "positive", instruction("ex2")(x / (1 << 32))


if __name__ == "__main__":
    directory = (
        Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
        / "tianyi/a100-imgedit"
    )
    directory.mkdir(parents=True, exist_ok=True)
    for name, values in build():
        data = values.cpu().numpy().tobytes()
        print(name, hashlib.sha256(data).hexdigest())
        (directory / f"{name}.bin").write_bytes(data)
