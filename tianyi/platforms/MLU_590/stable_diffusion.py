"""Run Stable Diffusion with the native MLU generator and FP32 matmul policy."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def load_pipeline(config, scheduler):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = True
    pipeline = load_sd_pipeline(config, device="mlu:0")
    if scheduler is not None:
        pipeline.scheduler = scheduler.from_config(pipeline.scheduler.config)
    return pipeline


def generate(pipe, prompt, **sampling):
    sampling["generator_device"] = "mlu:0"
    return generate_image(pipe, prompt, **sampling)


def run(model, description, *, scheduler=None):
    config_path = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        partial(load_pipeline, scheduler=scheduler),
        config_path,
        description,
        generate=generate,
    )
