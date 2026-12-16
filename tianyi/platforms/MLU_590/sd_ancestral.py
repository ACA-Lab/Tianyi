"""Use consecutive Philox counters for the initial latents and ancestral draws."""

import inspect
from itertools import count
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def generate(pipe, prompt, *, seed, **sampling):
    pipeline = inspect.getmodule(pipe.prepare_latents)
    scheduler = inspect.getmodule(pipe.scheduler.step)
    randn = pipeline.randn_tensor
    counters = count()

    def draw(*args, **kwargs):
        # Keep the MLU generator in step with both Diffusers callers.
        native = randn(*args, **kwargs)
        values = normal_noise(seed, next(counters), native.numel(), round_words=True)
        noise = torch.from_numpy(values.reshape(native.shape).astype("float16"))
        return noise.to(native.device)

    with (
        patch.object(pipeline, "randn_tensor", draw),
        patch.object(scheduler, "randn_tensor", draw),
    ):
        return generate_image(pipe, prompt, seed=seed, **sampling)
