"""Reconstruct an RGB image with SDXL VAE FP16 Fix on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.vae_reconstruction import load, main
from tianyi.models.vae_reconstruction import reconstruct as reconstruct_image

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_vae_fp16_fix/config.json"
reconstruct = partial(reconstruct_image, device="mlu:0")


def load_model():
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load(CONFIG, device="mlu:0")


if __name__ == "__main__":
    main(load_model, reconstruct)
