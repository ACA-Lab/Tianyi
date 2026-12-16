"""Fill a masked document region with FLUX-Text on MLU590."""

from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux_text.infer import load_pipeline as load

    torch.manual_seed(42)
    torch.mlu.manual_seed_all(42)
    pipe, model = load(config)
    positions = pipe.transformer.pos_embed.forward

    def cpu_positions(ids):
        # Diffusers computes the rotary frequencies in FP64.
        return tuple(table.to(ids.device) for table in positions(ids.cpu()))

    pipe.transformer.pos_embed.forward = cpu_positions
    return pipe, model


def edit(pipeline, request, sampling):
    from diffusers.pipelines.flux import pipeline_flux_fill

    from tianyi.models.flux_text.infer import edit as fill

    randn = pipeline_flux_fill.randn_tensor

    def draw(shape, **kwargs):
        # Advance the explicit generator and leave both VAE draws on the default RNG.
        native = randn(shape, **kwargs)
        noise, _ = normal_noise(kwargs["generator"].initial_seed(), prod(shape))
        noise += 0.0  # CUDA adds the mean after scaling, including for negative zero.
        return torch.from_numpy(noise).reshape(shape).to(native.dtype).to(native.device)

    with patch.object(pipeline_flux_fill, "randn_tensor", draw):
        fill(pipeline, request, sampling, generator_device="mlu")


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/flux_text/config.json"
    run_cli(load_pipeline, edit, config, __doc__, image_count=3)
