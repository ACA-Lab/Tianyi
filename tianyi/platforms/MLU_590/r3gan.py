"""Run the R3GAN generator with the archived MLU precision settings."""

from pathlib import Path

import torch
import torch_mlu

from tianyi.models.r3gan import main


def run(model):
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch_mlu.backends.cnnl.set_flags(_allow_tf32=True, _fp32_precision=None)
    torch_mlu.backends.mlu.custom.allow_tf32 = False
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    main(config, device="mlu:0")
