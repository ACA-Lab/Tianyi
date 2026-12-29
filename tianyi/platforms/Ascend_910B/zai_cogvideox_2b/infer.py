"""Run CogVideoX-2B on Ascend 910B."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.cogvideo import pipeline_cogvideox

from tianyi.models.video_diffusion import run_cli
from tianyi.models.zai_cogvideox_2b import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def load_pipeline(config):
    pipe = infer.load_pipeline(config, pipeline_class=infer.CogVideoXPipeline)
    rotary = pipe._prepare_rotary_positional_embeddings

    def position(height, width, num_frames, device):
        cos, sin = rotary(height, width, num_frames, torch.device("cpu"))
        return cos.to(device), sin.to(device)

    pipe._prepare_rotary_positional_embeddings = position
    return pipe


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(infer.__file__).with_name("config.json")
    with patch.object(pipeline_cogvideox, "randn_tensor", sfu_noise):
        run_cli(load_pipeline, config, device="npu:0", generator_device="npu:0")
