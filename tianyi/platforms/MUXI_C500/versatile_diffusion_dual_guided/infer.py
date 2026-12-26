"""Edit images with Versatile Diffusion dual guidance on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers.pipelines.deprecated.versatile_diffusion import (
    pipeline_versatile_diffusion_dual_guided as dual_guided,
)
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.versatile_diffusion_dual_guided import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, **kwargs):
    noise = randn_tensor(shape, generator=generator, **kwargs)
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values.astype(np.float16)).view_as(noise))


if __name__ == "__main__":
    with patch.object(dual_guided, "randn_tensor", draw_noise):
        infer.run_cli(
            infer.load_pipeline,
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
