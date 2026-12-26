"""Edit an RGB image with FLUX.2 Klein 4B on MLU590."""

from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux2_klein.model import load_pipeline as load_klein
    from tianyi.platforms.MLU_590.flux2_klein import (
        use_cpu_positions,
        use_fp32_masked_attention,
    )

    use_cpu_positions()
    pipe = load_klein(config, cpu_threads=4, offload_device="mlu:0")
    use_fp32_masked_attention(pipe, convert_boolean=True)
    return pipe


def edit(pipe, request, sampling):
    from diffusers.pipelines.flux2 import pipeline_flux2_klein

    from tianyi.models.flux2_klein.model import edit as edit_image

    randn = pipeline_flux2_klein.randn_tensor

    def draw(shape, **kwargs):
        native = randn(shape, **kwargs)
        noise, _ = normal_noise(kwargs["generator"].initial_seed(), prod(shape))
        return torch.from_numpy(noise).reshape(shape).to(native.dtype).to(native.device)

    with patch.object(pipeline_flux2_klein, "randn_tensor", draw):
        edit_image(pipe, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/flux2_klein_4b_edit/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
