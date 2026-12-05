"""Run pretrained SDXL pipelines on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl_pipeline
from tianyi.models.text_to_image import run_cli

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_pipeline(config, *, scheduler, upcast_vae):
    options = {**config["load_options"], "add_watermarker": False}
    config = {**config, "cpu_threads": None, "load_options": options}
    pipe = load_sdxl_pipeline(config, device="mlu:0", upcast_vae=upcast_vae)
    if scheduler is not None:
        pipe.scheduler = scheduler.from_config(pipe.scheduler.config)
    return pipe


def run_pretrained(model, description, *, scheduler=None, upcast_vae=False):
    run_cli(
        partial(load_pipeline, scheduler=scheduler, upcast_vae=upcast_vae),
        MODELS / model / "config.json",
        description,
    )
