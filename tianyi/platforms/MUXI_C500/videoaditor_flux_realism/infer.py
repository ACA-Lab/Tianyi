"""Generate images with the FLUX Realism LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.videoaditor_flux_realism import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    # Match the A100 draw before rounding the latent to BF16.
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", draw_noise):
        infer.run_cli(
            infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
