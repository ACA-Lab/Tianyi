"""Upscale an image with Nomos8k DAT on MLU590."""

import json
from pathlib import Path

import torch

from tianyi.models.sr_cli import main
from tianyi.platforms.MLU_590.dat import load_dat, upscale

CONFIG = Path(__file__).resolve().parents[3] / "models/nomos8k_dat_x4/config.json"


def load_model():
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_dat(json.loads(CONFIG.read_text())["checkpoint"])


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
