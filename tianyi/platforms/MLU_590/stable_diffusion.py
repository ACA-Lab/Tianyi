"""Run Stable Diffusion with the native MLU generator and FP32 matmul policy."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import generate_image, run_cli

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_pretrained(config, scheduler, *, upcast_vae=False):
    pipeline = load_sd_pipeline(config, device="mlu:0", upcast_vae=upcast_vae)
    if scheduler is not None:
        pipeline.scheduler = scheduler.from_config(pipeline.scheduler.config)
    return pipeline


def load_pipeline(config, scheduler):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = True
    return load_pretrained(config, scheduler)


def generate(pipe, prompt, **sampling):
    sampling["generator_device"] = "mlu:0"
    return generate_image(pipe, prompt, **sampling)


def run(model, description, *, scheduler=None):
    run_cli(
        partial(load_pipeline, scheduler=scheduler),
        MODELS / model / "config.json",
        description,
        generate=generate,
    )


def run_pretrained(model, description, *, scheduler=None, upcast_vae=False):
    run_cli(
        partial(load_pretrained, scheduler=scheduler, upcast_vae=upcast_vae),
        MODELS / model / "config.json",
        description,
    )


def run_single_file(model, description):
    run_cli(
        partial(
            load_embedded_single_file, scheduler_class=PNDMScheduler, device="mlu:0"
        ),
        MODELS / model / "config.json",
        description,
    )
