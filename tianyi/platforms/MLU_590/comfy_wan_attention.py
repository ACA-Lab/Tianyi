"""Apply native fused SDPA to contiguous ComfyUI Wan attention inputs."""

import torch


def enable_contiguous_self_attention(shape):
    enable_contiguous_attention(shape)


def enable_contiguous_attention(shape, *, context_length=None, flash_only=False):
    import comfy.ops

    key_shapes = {shape}
    if context_length is not None:
        heads, _, channels = shape
        key_shapes.add((heads, context_length, channels))
    original_attention = comfy.ops.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = args[0] if args else kwargs.get("attn_mask")
        if (
            mask is None
            and query.device.type == "mlu"
            and query.ndim == key.ndim == value.ndim == 4
            and query.shape[1:] == shape
            and key.shape[1:] == value.shape[1:]
            and key.shape[1:] in key_shapes
        ):
            with torch.backends.mlu.sdp_kernel(
                enable_flash=True,
                enable_math=False,
                enable_mem_efficient=not flash_only,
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
