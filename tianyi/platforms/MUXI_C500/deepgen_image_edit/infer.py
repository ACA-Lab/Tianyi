"""Edit an image with DeepGen on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import deepgen_pipeline
import torch
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.deepgen_image_edit import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


if __name__ == "__main__":
    # Only the denoising latent uses the request seed. The VAE samples separately.
    with patch.object(deepgen_pipeline, "randn_tensor", draw_noise):
        infer.run_cli(
            infer.load_pipeline,
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
