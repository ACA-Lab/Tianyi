"""Edit an image with OmniGen v1 on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch import randn

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def diffusion_noise(*shape, generator=None, **kwargs):
    # VAE sampling uses the default device stream.
    native = randn(*shape, generator=generator, **kwargs)
    if generator is None:
        return native
    values = normal_noise(generator.initial_seed(), 0, native.numel(), round_words=True)
    return torch.from_numpy(values).reshape_as(native).to(native.device)


def edit(pipe, request, sampling):
    from tianyi.models.omnigen_v1 import infer

    with patch.object(torch, "randn", diffusion_noise):
        infer.edit(pipe, request, sampling)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.omnigen_v1.infer import load_pipeline

    config = Path(__file__).resolve().parents[3] / "models/omnigen_v1/config.json"
    run_cli(partial(load_pipeline, device="mlu:0"), edit, config, __doc__)
