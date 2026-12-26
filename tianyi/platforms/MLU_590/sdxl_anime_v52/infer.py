"""Generate an illustration with SDXL Anime V5.2 on MLU590."""

from functools import partial
from importlib import import_module
from math import prod
from unittest.mock import patch

import numpy as np
import torch

from tianyi.models.text_to_image import generate_image
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import run


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.sdxl_anime_v52.infer import load_pipeline as load_anime

    return load_anime(config, device="mlu:0")


def sample_noise(seed, index, count):
    if index == 0:
        return normal_noise(seed, count)[0]

    # The V5.2 run used NumPy's FP32 logarithm and sine for ancestral steps.
    x, y = philox_pair(seed, index, count)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    radius = np.sqrt(-2 * np.log(x.astype(np.float32) * scale + scale / 2))
    angle = y.astype(np.float32) * turn + turn / 2
    return radius * np.sin(angle)


def generate(pipe, prompt, **sampling):
    pipeline = import_module(type(pipe).__module__)
    scheduler = import_module(type(pipe.scheduler).__module__)
    index = 0

    def draw(randn, shape, *, generator, **kwargs):
        nonlocal index
        native = randn(shape, generator=generator, **kwargs)
        noise = sample_noise(generator.initial_seed(), index, prod(shape))
        index += 1
        return (
            torch.from_numpy(noise.astype("float16")).reshape(shape).to(native.device)
        )

    with (
        patch.object(pipeline, "randn_tensor", partial(draw, pipeline.randn_tensor)),
        patch.object(scheduler, "randn_tensor", partial(draw, scheduler.randn_tensor)),
    ):
        return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run("sdxl_anime_v52", __doc__, loader=load_pipeline, generate_image_fn=generate)
