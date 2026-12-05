"""Run the shared CartoonGAN generator on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.cartoongan.model import edit
from tianyi.models.cartoongan.model import load_pipeline as load_cartoongan
from tianyi.models.image_to_image import run_cli

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_pipeline(config):
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_cartoongan(config, device="mlu:0")


def run(model, description):
    run_cli(
        load_pipeline,
        edit,
        MODELS / model / "config.json",
        description,
        prompt_required=False,
    )
