"""Run Wan 2.2 experts with model offload and the CPU UniPC corrector."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.linalg import solve

from tianyi.models.video_diffusion import run_cli, write_video
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def solve_coefficients(matrix, rhs):
    return solve(matrix.cpu(), rhs.cpu()).to(rhs.device)


def run(model, load_pipeline, *, image_conditioned=False, save_video=write_video):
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
    run_cli(
        load,
        config,
        save_video=save_video,
        image_conditioned=image_conditioned,
        offload_device="mlu:0",
    )
