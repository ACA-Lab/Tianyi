"""Generate Haru no Sumi illustrations on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.haru_no_sumi import infer
from tianyi.platforms.MUXI_C500._sd15_projections import use_fixed_projections
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    # Advance the C500 generator and use A100 rounding for the initial PNDM noise.
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel(), positive_zero=True)
    return noise.copy_(torch.from_numpy(values).view_as(noise))


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    use_fixed_projections(pipe.unet)
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_stable_diffusion, "randn_tensor", draw_noise):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
