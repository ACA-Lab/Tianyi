"""Apply native fused SDPA to contiguous ComfyUI Wan attention inputs."""

import torch


def enable_contiguous_self_attention(shape):
    import comfy.ops

    original_attention = comfy.ops.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is None
            and query.device.type == "mlu"
            and query.ndim == key.ndim == value.ndim == 4
            and query.shape[1:] == key.shape[1:] == value.shape[1:] == shape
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
