"""Run the BF16 experts reconstructed from NVIDIA Wan2.2 checkpoints."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.linalg import solve

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def solve_coefficients(matrix, rhs):
    return solve(matrix.cpu(), rhs.cpu()).to(rhs.device)


def run(model, load_pipeline):
    def load(config):
        pipe = load_pipeline(config)
        # Only the UniPC corrector's 2 × 2 FP32 system needs a CPU solve.
        scheduler = pipe.scheduler
        scheduler.multistep_uni_c_bh_update = patch(
            "torch.linalg.solve", solve_coefficients
        )(scheduler.multistep_uni_c_bh_update)
        return pipe

    prepare_runtime()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(load, config, offload_device="mlu:0")
