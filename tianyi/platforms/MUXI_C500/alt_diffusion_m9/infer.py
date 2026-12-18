"""Generate images from multilingual prompts with AltDiffusion-m9 on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.deprecated.alt_diffusion import pipeline_alt_diffusion
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.alt_diffusion_m9 import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    # Advance the C500 generator and use A100 rounding for the initial PNDM noise.
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel(), positive_zero=True)
    return noise.copy_(torch.from_numpy(values).view_as(noise))


if __name__ == "__main__":
    with patch.object(pipeline_alt_diffusion, "randn_tensor", draw_noise):
        infer.run_cli(
            infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
