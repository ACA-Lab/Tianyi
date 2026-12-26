"""Fill masked text in a document with FLUX-Text on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux_fill
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.flux_text import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


if __name__ == "__main__":
    # Only the fill latent uses the request seed. Both VAE samples use the global RNG.
    with patch.object(pipeline_flux_fill, "randn_tensor", draw_noise):
        infer.run_cli(
            infer.load_pipeline,
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            image_count=3,
        )
