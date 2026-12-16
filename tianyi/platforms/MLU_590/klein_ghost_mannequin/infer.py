"""Generate ghost mannequin product photos on MLU590 with FLUX.2 Klein Base."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.klein_ghost_mannequin.infer import load_pipeline as load_klein
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    torch.set_num_threads(6)
    use_cpu_positions()
    return load_klein(config, device="mlu")


def normal_pair(x, y):
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    radius = np.sqrt(-2 * np.log(x.astype(np.float32) * scale + scale / 2))
    angle = y.astype(np.float32) * turn + turn / 2
    return radius * np.sin(angle), radius * np.cos(angle)


def draw(shape, *, generator, device, dtype):
    # The 1024 × 1024 latent spans both normal pairs of the A100 Philox launch.
    x, y, z, w = philox_words(generator.initial_seed(), 0, 108 * 2048)
    noise = np.concatenate((*normal_pair(x, y), *normal_pair(z, w)))
    generator.set_offset(4)
    return (
        torch.from_numpy(noise[: math.prod(shape)]).reshape(shape).to(dtype).to(device)
    )


def generate(pipe, prompt, **sampling):
    from diffusers.pipelines.flux2 import pipeline_flux2_klein

    with patch.object(pipeline_flux2_klein, "randn_tensor", draw):
        return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/klein_ghost_mannequin"
    run_cli(
        load_pipeline,
        model / "config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
