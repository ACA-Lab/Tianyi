"""Generate a Bernini-R video from the MLX BF16 checkpoint on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.bernini_r_mlx_bf16.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.mlu.set_device(0)
    set_precision()
    main(device="mlu:0")
