"""Generate video with Animov 0.1.1 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/animov_0_1_1/config.json"

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None

    from tianyi.models.animov_0_1_1.infer import load_pipeline

    set_precision()
    run_cli(
        load_pipeline,
        CONFIG,
        resident_device="mlu:0",
        generator_device="mlu:0",
        inference_context=torch.no_grad,
    )
