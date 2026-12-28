"""Generate a 384p video with Pyramid-Flow MiniFlux on Ascend 910B."""

from pathlib import Path
from unittest.mock import patch

import torch
from pyramid_dit import pyramid_dit_for_video_gen_pipeline as pipeline

from tianyi.models.pyramid_flow_miniflux import infer
from tianyi.models.pyramid_video import ProjectedPyramidFlow, run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def initial_latents(shape, *, generator, device, dtype):
    # The device draw must leave the CPU stream untouched for the block projections.
    return draw_noise(
        shape,
        generator=generator or torch.default_generator,
        device=device,
        dtype=dtype,
    )


if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with patch.object(pipeline, "randn_tensor", initial_latents):
        run_cli(config, ProjectedPyramidFlow, device="npu")
