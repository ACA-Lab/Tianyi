"""Share one Philox stream between the VAE and the SD 1.5 editing pipeline."""

from functools import partial
from importlib import import_module
from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def run_edit(pipe, request, sampling, *, edit):
    offsets = count()

    def draw(shape, *, generator, device, dtype):
        values = normal_block(generator.initial_seed(), shape, next(offsets))
        return torch.from_numpy(values).to(device=device, dtype=dtype)

    pipeline = import_module(type(pipe).__module__)
    with (
        patch.object(pipeline, "randn_tensor", draw),
        patch.object(vae, "randn_tensor", draw),
    ):
        edit(pipe, request, sampling, generator_device="cpu")


def main(name, loader, edit):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        partial(loader, device="npu:0"), partial(run_edit, edit=edit), config, __doc__
    )
