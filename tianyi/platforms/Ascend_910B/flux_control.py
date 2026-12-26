"""Run FLUX.1 Control with a shared PyTorch 2.6 noise stream per image."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import FluxControlPipeline
from diffusers.models.autoencoders import vae
from diffusers.pipelines.flux import pipeline_flux_control

from tianyi.models.flux_control import generate
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_pipeline(config):
    return FluxControlPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    ).to("npu:0")


@contextmanager
def sampling():
    use_fp32()
    torch.set_num_threads(4)
    current = None

    def draw(shape, *, generator, device, dtype):
        nonlocal current
        # The VAE consumes the first draw and the initial latent consumes the next.
        seed = None if current is generator else generator.initial_seed()
        current = generator
        return cpu_noise(worker, seed, shape, dtype).to(device)

    with (
        start_generator() as worker,
        patch.object(vae, "randn_tensor", draw),
        patch.object(pipeline_flux_control, "randn_tensor", draw),
    ):
        yield


def main(name):
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with sampling():
        run_cli(load_pipeline, generate, config, __doc__)
