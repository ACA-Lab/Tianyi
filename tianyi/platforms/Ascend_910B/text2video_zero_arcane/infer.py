"""Generate a four-frame Text2Video-Zero Arcane clip on Ascend 910B."""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch.nn.functional as F
from diffusers import PNDMScheduler, TextToVideoZeroPipeline
from diffusers.pipelines.text_to_video_synthesis import (
    pipeline_text_to_video_zero as pipeline,
)

from tianyi.models.text2video_zero import generate
from tianyi.models.text2video_zero_arcane import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


class HostPNDM(PNDMScheduler):
    def step(self, model_output, timestep, sample, **kwargs):
        result = super().step(
            model_output.cpu(), timestep.item(), sample.cpu(), **kwargs
        )
        result.prev_sample = result.prev_sample.to(sample.device)
        return result


def sample_grid(latent, grid, **kwargs):
    # Nearest sampling copies FP16 values exactly through the CPU FP32 kernel.
    return F.grid_sample(
        latent.float(), grid.float(), align_corners=False, **kwargs
    ).to(latent.dtype)


class AscendTextToVideoZero(TextToVideoZeroPipeline):
    def __call__(self, *args, **kwargs):
        self.scheduler = HostPNDM.from_config(self.scheduler.config)
        warp = pipeline.create_motion_field_and_warp_latents
        offsets = count()

        def host_warp(*, latents, **motion):
            return warp(latents=latents.cpu(), **motion).to(latents.device)

        def draw(shape, **options):
            # The first frame and the three warped latents each consume one Philox block.
            return sfu_noise(shape, counter=next(offsets), **options)

        with (
            patch.object(pipeline, "randn_tensor", draw),
            patch.object(pipeline, "grid_sample", sample_grid),
            patch.object(pipeline, "create_motion_field_and_warp_latents", host_warp),
        ):
            return super().__call__(*args, **kwargs)


if __name__ == "__main__":
    use_fp32()
    generate(
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        device="npu:0",
        pipeline_class=AscendTextToVideoZero,
    )
