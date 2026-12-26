"""Use native fused MLU attention with contiguous Wan queries and keys."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend


def enable_long_self_attention(*, require_strided=False):
    original_attention = F.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        mask = kwargs.get("attn_mask", args[0] if args else None)
        if (
            mask is None
            and query.device.type == key.device.type == value.device.type == "mlu"
            and query.dtype == key.dtype == value.dtype
            and query.dtype in (torch.float16, torch.bfloat16)
            and query.shape[-2] == key.shape[-2] == value.shape[-2] > 4096
            and (
                not require_strided
                or (
                    query.ndim == key.ndim == value.ndim == 4
                    and any(tensor.stride(-1) != 1 for tensor in (query, key, value))
                )
            )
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

    F.scaled_dot_product_attention = attention


def native_qk_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    query, key = query.contiguous(), key.contiguous()
    backend = torch.backends.mlu
    math_enabled = backend.math_sdp_enabled()
    backend.enable_math_sdp(False)
    try:
        selected = torch.ops.aten._fused_sdp_choice.default(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        if selected != SDPBackend.OVERRIDEABLE:
            raise RuntimeError(
                "Wan self-attention requires the native fused MLU kernel"
            )
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    finally:
        backend.enable_math_sdp(math_enabled)
