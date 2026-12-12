"""Run a published SD 1.5 Diffusers pipeline in FP16 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def run(model, description, *, generator_device):
    for module in ("transformer_engine", "xformers", "mistral_common", "deepspeed"):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401

    from tianyi.models.stable_diffusion import load_pipeline

    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        description,
        sampling_overrides={"generator_device": generator_device},
    )


def load_pretrained(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion import load_pipeline as load_sd
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_sd(config, device="mlu:0")
