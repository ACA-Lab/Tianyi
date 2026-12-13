"""Animate an image with Wan2.2 General I2V LoRA on MLU590."""

from pathlib import Path

import torch
from lightx2v.models.schedulers.wan import scheduler

from tianyi.models.wan_distilled_lightx2v import generate

_solve = scheduler._solve_coefficients


def solve_corrector(matrix, rhs):
    if matrix.device.type != "mlu" or matrix.shape != (2, 2) or rhs.shape != (2,):
        return _solve(matrix, rhs)

    # The second-order UniPC system has rows [1, 1] and [r, 1].
    first = (rhs[0] - rhs[1]) / (matrix[0, 0] - matrix[1, 0])
    return torch.stack((first, rhs[0] - first))


if __name__ == "__main__":
    scheduler._solve_coefficients = solve_corrector
    models = Path(__file__).resolve().parents[3] / "models"
    generate(models / "wan22_general_i2v_lora/config.json")
