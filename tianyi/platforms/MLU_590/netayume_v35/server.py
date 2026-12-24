"""Keep NetaYume's attention, RMSNorm and modulation in BF16 on MLU590."""

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.comfy_z_image_server import run

native_linear = F.linear
native_rms_norm = F.rms_norm


def rms_norm(input, normalized_shape, weight=None, eps=None):
    if (
        input.device.type != "mlu"
        or input.dtype != torch.bfloat16
        or normalized_shape not in ((2304,), [2304])
        or eps is None
        or weight is None
        or weight.dtype != input.dtype
    ):
        return native_rms_norm(input, normalized_shape, weight, eps)
    power = input.square().mean(dim=-1, keepdim=True)
    return input * torch.rsqrt(power + eps) * weight


def linear(input, weight, bias=None):
    if (
        input.device.type != "mlu"
        or input.dtype != torch.bfloat16
        or bias is None
        or weight.dtype != input.dtype
        or bias.dtype != input.dtype
        or weight.shape[0] != 4 * 2304
    ):
        return native_linear(input, weight, bias)
    return native_linear(input, weight) + bias


def attention(query, key, value, mask, scale):
    # Split queries only. Every softmax still sees the full set of keys.
    factor = scale**0.5
    keys = key.transpose(-1, -2) * factor
    chunks = []
    for start in range(0, query.size(-2), 1024):
        rows = slice(start, start + 1024)
        logits = (query[..., rows, :] * factor) @ keys
        if mask is not None:
            bias = mask if mask.shape[-2] == 1 else mask[..., rows, :]
            if bias.dtype == torch.bool:
                logits.masked_fill_(~bias, float("-inf"))
            else:
                logits.add_(bias.to(query.dtype))
        weights = logits.softmax(dim=-1)
        if mask is not None:
            weights.masked_fill_(logits.isneginf().all(-1, keepdim=True), 0)
        chunks.append(weights @ value)
    return torch.cat(chunks, dim=-2)


def prepare():
    from comfy import ops

    native = ops.scaled_dot_product_attention

    def attend(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        if (
            q.device.type == "mlu"
            and q.dtype == torch.bfloat16
            and q.ndim == 4
            and q.shape[-1] == 96
            and q.size(-2) >= 4096
            and q.shape == k.shape == v.shape
            and not (dropout_p or is_causal or kwargs.get("enable_gqa"))
        ):
            return attention(
                q, k, v, attn_mask, kwargs.get("scale") or q.size(-1) ** -0.5
            )
        return native(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            **kwargs,
        )

    ops.scaled_dot_product_attention = attend
    F.rms_norm = rms_norm
    F.linear = linear


if __name__ == "__main__":
    run(prepare)
