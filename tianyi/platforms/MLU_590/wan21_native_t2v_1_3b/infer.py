"""Run the native Wan2.1 T2V 1.3B pipeline on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.remade_wan_t2v import sdpa
from tianyi.platforms.MLU_590.wan_rotary import cached_rotation

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None

    torch.set_num_threads(8)
    set_precision()

    from wan.modules import model

    from tianyi.models.wan21_native_t2v_1_3b.infer import main

    rotate = cached_rotation()

    def rope_apply(x, grid_sizes, freqs):
        # Native Wan returns FP32 even when the projections use BF16.
        return rotate(x.float(), grid_sizes, freqs)

    model.rope_apply = rope_apply
    model.flash_attention = sdpa
    main()
