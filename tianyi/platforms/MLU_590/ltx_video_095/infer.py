"""Generate 161-frame clips with LTX-Video 0.9.5 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.ltx_video import use_cpu_rotary_tables
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    from diffusers import LTXPipeline

    from tianyi.models.diffusers_video_checkpoint import load_pipeline as load_video

    pipe = load_video(config, pipeline_class=LTXPipeline)
    use_cpu_rotary_tables(pipe)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    for module in ("flash_attn", "bitsandbytes", "peft"):
        sys.modules[module] = None
    torch.set_num_threads(8)
    config = Path(__file__).resolve().parents[3] / "models/ltx_video_095/config.json"
    run_cli(load_pipeline, config, offload_device="mlu:0")
