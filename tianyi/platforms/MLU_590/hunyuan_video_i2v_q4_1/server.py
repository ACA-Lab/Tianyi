"""Use MLU flash attention for HunyuanVideo's 24-head transformer blocks."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy import ops

    original = ops.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is None
            and query.device.type == "mlu"
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.shape == key.shape == value.shape
            and query.ndim == 4
            and query.shape[:2] == (1, 24)
            and query.shape[-1] == 128
        ):
            # RoPE leaves heads interleaved. The single-stream V also shares a projection.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return original(
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    *args,
                    **kwargs,
                )
        return original(query, key, value, *args, **kwargs)

    ops.scaled_dot_product_attention = attention


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
