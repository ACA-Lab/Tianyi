"""Generate HunyuanVideo clips on MLU590 with Diffusers."""

import sys
from pathlib import Path

import torch

from tianyi.models.hunyuan_video import load_hunyuanvideo
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/hunyuan_video_diffusers/config.json"
)


def load_pipeline(config):
    pipe = load_hunyuanvideo(config)
    # Keep the base of the rotary frequency calculation in FP32 on MLU.
    rope = pipe.transformer.rope
    rope.theta = torch.tensor(rope.theta, dtype=torch.float32, device="mlu:0")
    return pipe


if __name__ == "__main__":
    for package in ("deepspeed", "deepspeed_mlu", "transformer_engine"):
        sys.modules[package] = None
    set_precision()
    run_cli(load_pipeline, CONFIG, offload_device="mlu:0")
