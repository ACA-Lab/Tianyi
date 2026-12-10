"""Run the Wan2.1 LongCat checkpoints that use the MLU UniPC coefficient solve."""

import sys
import warnings
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.unipc import solve

_native_solve = torch.linalg.solve


def solve_coefficients(matrix, rhs, **kwargs):
    if matrix.device.type != "mlu":
        return _native_solve(matrix, rhs, **kwargs)
    if matrix.shape != (2, 2) or rhs.numel() != 2 or kwargs:
        raise ValueError("Expected a two-by-two UniPC coefficient system on MLU")
    return solve(matrix, rhs.reshape(-1)).reshape(rhs.shape)


def run(model_name):
    for optional in ("deepspeed", "flash_attn", "transformer_engine", "xformers"):
        sys.modules[optional] = None
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )

    from tianyi.models.video_diffusion import run_cli, write_rounded_video
    from tianyi.models.wan_longcat import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    config = Path(__file__).resolve().parents[2] / "models" / model_name / "config.json"
    set_precision()
    torch.linalg.solve = solve_coefficients
    run_cli(
        load_pipeline, config, save_video=write_rounded_video, offload_device="mlu:0"
    )
