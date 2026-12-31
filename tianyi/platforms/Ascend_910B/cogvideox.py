"""Run CogVideoX on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import CogVideoXImageToVideoPipeline, CogVideoXPipeline
from diffusers.models.autoencoders import vae
from diffusers.pipelines.cogvideo import (
    pipeline_cogvideox,
    pipeline_cogvideox_image2video,
)

from tianyi.models.cogvideo_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def load_on_ascend(config, *, pipeline_class=CogVideoXPipeline):
    pipe = load_pipeline(config, pipeline_class=pipeline_class)
    use_cpu_rotary(pipe)
    return pipe


def use_cpu_rotary(pipe):
    rotary = pipe._prepare_rotary_positional_embeddings

    def position(height, width, num_frames, device):
        cos, sin = rotary(height, width, num_frames, torch.device("cpu"))
        return cos.to(device), sin.to(device)

    pipe._prepare_rotary_positional_embeddings = position


def main(name):
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with patch.object(pipeline_cogvideox, "randn_tensor", sfu_noise):
        run_cli(load_on_ascend, config, device="npu:0", generator_device="npu:0")


def image_to_video(name):
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    load = partial(load_on_ascend, pipeline_class=CogVideoXImageToVideoPipeline)
    # Sampling the image posterior consumes the first Philox block.
    video_noise = partial(sfu_noise, counter=1)
    with (
        patch.object(vae, "randn_tensor", sfu_noise),
        patch.object(pipeline_cogvideox_image2video, "randn_tensor", video_noise),
    ):
        run_cli(
            load,
            config,
            device="npu:0",
            generator_device="npu:0",
            image_conditioned=True,
        )
