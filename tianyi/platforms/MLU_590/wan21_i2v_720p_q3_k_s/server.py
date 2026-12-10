"""Run Wan2.1 I2V's native ComfyUI graph on MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_unipc import install
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.self_forcing import (
    enable_reflection_pad,
    solve_coefficients,
)

# 49 frames yield 13 latent frames. A 2×2 patch spans four latent pixels.
SELF_ATTENTION_SHAPE = (40, 13 * (1280 // 8) * (720 // 8) // 4, 128)


def prepare_wan():
    import comfy.ops

    original_attention = comfy.ops.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is None
            and query.device.type == "mlu"
            and query.ndim == key.ndim == value.ndim == 4
            and query.shape[1:]
            == key.shape[1:]
            == value.shape[1:]
            == SELF_ATTENTION_SHAPE
        ):
            with torch.backends.mlu.sdp_kernel(
                enable_flash=True,
                enable_math=False,
                enable_mem_efficient=True,
                enable_cudnn=False,
            ):
                return original_attention(
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    *args,
                    **kwargs,
                )
        return original_attention(query, key, value, *args, **kwargs)

    comfy.ops.scaled_dot_product_attention = attention
    install(solve_coefficients)
    enable_reflection_pad()


if __name__ == "__main__":
    run(prepare_wan)
