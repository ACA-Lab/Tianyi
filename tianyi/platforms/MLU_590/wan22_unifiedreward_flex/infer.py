"""Generate video with the two Wan2.2 UnifiedReward Flex experts on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.linalg import solve

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def solve_coefficients(matrix, rhs):
    return solve(matrix.cpu(), rhs.cpu()).to(rhs.device)


def load_pipeline(config):
    from tianyi.models.wan22_unifiedreward_flex.infer import load_pipeline as load_wan

    pipe = load_wan(config)
    scheduler = pipe.scheduler
    # Only the UniPC corrector needs the 2 × 2 FP32 solve.
    scheduler.multistep_uni_c_bh_update = patch(
        "torch.linalg.solve", solve_coefficients
    )(scheduler.multistep_uni_c_bh_update)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(6)
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "wan22_unifiedreward_flex/config.json",
        offload_device="mlu:0",
    )
