"""Generate a video with T2V Sketch Checkpoint 2500 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/t2v_sketch_checkpoint/config.json"
)

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None

    from tianyi.models.t2v_sketch_checkpoint.infer import load_pipeline

    set_precision()
    torch.set_num_threads(8)
    run_cli(
        load_pipeline,
        CONFIG,
        save_video=write_truncated_video,
        resident_device="mlu:0",
        generator_device="mlu:0",
    )
