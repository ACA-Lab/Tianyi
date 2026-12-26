"""Generate a 1024 × 1024 image from a prompt and a MiDaS depth map on MLU590."""

from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_components(config):
    prepare_runtime()
    from evaluation.geneval.prepare_midas import cached_depth
    from tianyi.models.sdxl_t2i_adapter import load_pipeline

    return load_pipeline(config, device="mlu:0"), cached_depth(
        config["depth_estimator"]
    )


def initial_noise(randn, shape, *, generator, **kwargs):
    native = randn(shape, generator=generator, **kwargs)
    noise = normal_noise(generator.initial_seed(), 0, native.numel(), round_words=True)
    return torch.from_numpy(noise.astype("float16")).view(shape).to(native.device)


def generate(components, request, sampling):
    from tianyi.models.midas_depth import generate as sample

    pipeline = import_module(type(components[0]).__module__)
    draw = partial(initial_noise, pipeline.randn_tensor)
    with patch.object(pipeline, "randn_tensor", draw):
        sample(components, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/t2i_adapter_midas_sdxl/config.json"
    )
    run_cli(load_components, generate, config, __doc__)
