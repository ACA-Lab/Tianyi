"""Generate videos with the Bernini-R 1.3B Diffusers renderer on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.platforms.MLU_590.bernini_r_1_3b_diffusers.attention import (
    flash_attn_varlen_func,
)
from tianyi.platforms.MLU_590.unipc import solve

solve_native = torch.linalg.solve


def solve_unipc(matrix, rhs, *, left=True, out=None):
    if matrix.device.type == "mlu":
        if not left or out is not None:
            raise NotImplementedError("Bernini requires a left UniPC solve")
        return solve(matrix, rhs)
    return solve_native(matrix, rhs, left=left, out=out)


if __name__ == "__main__":
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    import_utils._peft_available = False
    import_utils._flash_attn_available = False
    torch.set_float32_matmul_precision("high")
    torch.linalg.solve = solve_unipc

    from bernini import attention

    attention._BACKEND = "fa2"
    attention._flash_varlen = flash_attn_varlen_func

    from tianyi.models.bernini_r_1_3b_diffusers.infer import main

    main(device="mlu:0")
