"""Preserve the Diffusion-DPO projection and FP32 VAE attention boundaries."""

import math
from functools import partial
from struct import pack, unpack

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.sdxl_split_k import split_k_linear


def _split_tf32(value):
    high = (value.contiguous().view(torch.int32) & -8192).view(torch.float32)
    residual = value - high
    low = ((residual.contiguous().view(torch.int32) + 4096) & -8192).view(torch.float32)
    return high, low


def _fast_f32_mm(left, right):
    left_high, left_low = _split_tf32(left)
    right_high, right_low = _split_tf32(right)
    output = left.new_zeros((left.shape[0], right.shape[1]))
    # Keep the archived CUTLASS K tile and the order of its three TF32 products.
    for start in range(0, left.shape[1], 32):
        end = start + 32
        output = torch.addmm(output, left_low[:, start:end], right_high[start:end])
        output = torch.addmm(output, left_high[:, start:end], right_low[start:end])
        output = torch.addmm(output, left_high[:, start:end], right_high[start:end])
    return output


def _vae_attention(q, k, v, scale):
    scale = unpack(
        "f", pack("f", 1 / math.sqrt(q.shape[-1]) if scale is None else scale)
    )[0]
    log2e = unpack("f", pack("f", math.log2(math.e)))[0]
    output = q.new_empty((*q.shape[:-1], v.shape[-1]))
    for batch in range(q.shape[0]):
        for head in range(q.shape[1]):
            query, key, value = q[batch, head], k[batch, head], v[batch, head]
            maximum = q.new_full((query.shape[0], 1), -math.inf)
            denominator = torch.zeros_like(maximum)
            accumulator = q.new_zeros((query.shape[0], value.shape[-1]))
            for start in range(0, key.shape[0], 128):
                end = min(start + 128, key.shape[0])
                logits = (_fast_f32_mm(query, key[start:end].t()) * scale) * log2e
                updated = torch.maximum(maximum, logits.amax(-1, keepdim=True))
                rescale = torch.exp2(maximum - updated)
                probabilities = torch.exp2(logits - updated)
                denominator = denominator * rescale + probabilities.sum(
                    -1, keepdim=True
                )
                product = _fast_f32_mm(probabilities, value[start:end])
                if end == key.shape[0]:
                    alpha = denominator.reciprocal()
                    accumulator = torch.addcmul(
                        accumulator * (alpha * rescale), product, alpha
                    )
                else:
                    accumulator = accumulator * rescale + product
                maximum = updated
            output[batch, head] = accumulator
    return output


def attention(native, q, k, v, *args, **kwargs):
    if q.dtype == torch.float32 and q.shape[-1] == 512:
        assert not args and kwargs.get("attn_mask") is None
        assert kwargs.get("dropout_p", 0.0) == 0.0 and not kwargs.get(
            "is_causal", False
        )
        return _vae_attention(q, k, v, kwargs.get("scale"))
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return native(q, k, v, *args, **kwargs)


def _linear(module, original, feed_forward, value):
    if value.dtype == module.weight.dtype == torch.float16:
        result = split_k_linear(
            module, value, feed_forward=feed_forward, explicit_rtne=True
        )
        if result is not None:
            return result
    return original(value)


def use_dpo_precision(pipe):
    for component in (pipe.text_encoder, pipe.text_encoder_2, pipe.unet):
        for module in component.modules():
            if isinstance(module, torch.nn.Linear):
                module.forward = partial(
                    _linear, module, module.forward, component is pipe.unet
                )
    use_fp16_group_norm(pipe.unet)
