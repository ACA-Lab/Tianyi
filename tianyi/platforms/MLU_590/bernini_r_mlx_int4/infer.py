"""Generate a video from the Bernini-R MLX INT4 checkpoint on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.bernini_r_mlx_bf16.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.mlu.set_device(0)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3] / "models/bernini_r_mlx_int4/config.json"
    )
    main(config, __doc__, device="mlu:0")
