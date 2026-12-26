"""Edit an image with FLUX.1 Kontext and a LoRA adapter."""

import math
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux_kontext

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, edit, fit_image, load_base
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_noise


def load_pipeline(config):
    pipe = load_base()
    apply_lora(pipe, config["lora"])
    return pipe, config.get("prompt_prefix", "")


def main(name, *, loader=load_pipeline, prepare_image=fit_image, cpu_generator=False):
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"

    def load(config):
        pipe, prefix = loader(config)
        return pipe.to("npu:0"), prefix

    def draw(shape, *, generator, device, dtype):
        seed = generator.initial_seed()
        if worker is not None:
            return cpu_noise(worker, seed, shape, dtype).to(device)
        return (
            torch.from_numpy(normal_noise(seed, math.prod(shape)))
            .reshape(shape)
            .to(device=device, dtype=dtype)
        )

    # Kontext uses the VAE mode, so only the initial latent consumes random numbers.
    with ExitStack() as stack:
        worker = stack.enter_context(start_generator()) if cpu_generator else None
        stack.enter_context(patch.object(pipeline_flux_kontext, "randn_tensor", draw))
        run_cli(
            load,
            partial(edit, prepare_image=prepare_image, generator_device="cpu"),
            config,
            __doc__,
        )
