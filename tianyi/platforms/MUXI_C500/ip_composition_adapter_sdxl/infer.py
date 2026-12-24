"""Run the SDXL IP Composition Adapter on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.image_to_image import run_cli
from tianyi.models.ip_composition_adapter_sdxl import infer as reference
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def initial_noise(shape, *, generator, device, dtype):
    # Advance the device generator and reproduce the A100 latent for this seed.
    latent = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), latent.numel())
    return latent.copy_(torch.from_numpy(values).view(shape))


if __name__ == "__main__":
    config = Path(reference.__file__).with_name("config.json")
    with patch.object(pipeline_stable_diffusion_xl, "randn_tensor", initial_noise):
        run_cli(reference.load_pipeline, reference.generate, config, __doc__)
