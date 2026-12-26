"""Generate AnyFlow Wan 1.3B videos on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.utils.torch_utils import randn_tensor
from far.pipelines import pipeline_wan_anyflow

from tianyi.models.anyflow_wan_13b import infer
from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


if __name__ == "__main__":
    with patch.object(pipeline_wan_anyflow, "randn_tensor", draw_noise):
        run_cli(
            infer.load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            save_video=write_truncated_video,
        )
