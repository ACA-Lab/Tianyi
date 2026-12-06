"""Run the Klein Metal normalization and RoPE factories with MLX CUDA ops."""

import mlx.core as mx
from mflux.models.flux2.model.flux2_transformer.klein_fast import blocks


def norm_rope(qkv, norm_q, norm_k, cos, sin, spec):
    batch, length, _ = qkv.shape
    shape = (batch, length, spec.num_heads, spec.head_dim)
    dim = spec.dim
    query = qkv[:, :, :dim].reshape(shape).transpose(0, 2, 1, 3).astype(mx.float32)
    key = (
        qkv[:, :, dim : 2 * dim].reshape(shape).transpose(0, 2, 1, 3).astype(mx.float32)
    )
    value = qkv[:, :, 2 * dim : 3 * dim].reshape(shape).transpose(0, 2, 1, 3)
    cos = cos.astype(mx.float32)
    sin = sin.astype(mx.float32)

    def apply(tensor, weight):
        inverse_rms = mx.rsqrt(
            mx.sum(tensor * tensor, axis=-1, keepdims=True) / spec.head_dim
            + spec.rms_norm_eps
        )
        normalized = tensor * inverse_rms * weight.astype(mx.float32)
        return blocks._apply_rope_bshd(normalized, cos, sin).astype(mx.bfloat16)

    return apply(query, norm_q), apply(key, norm_k), value.astype(mx.bfloat16)


def single_factory(spec, _sequence_length):
    def kernel(*, inputs, **kwargs):
        qkv, norm_q, norm_k, cos, sin = inputs
        return norm_rope(qkv, norm_q, norm_k, cos, sin, spec)

    return kernel


def double_factory(spec, _image_length, text_length):
    def kernel(*, inputs, **kwargs):
        image_qkv, text_qkv, norm_q, norm_k, norm_text_q, norm_text_k, cos, sin = inputs
        text = norm_rope(
            text_qkv,
            norm_text_q,
            norm_text_k,
            cos[:text_length],
            sin[:text_length],
            spec,
        )
        image = norm_rope(
            image_qkv, norm_q, norm_k, cos[text_length:], sin[text_length:], spec
        )
        return tuple(
            mx.concatenate([left, right], axis=2)
            for left, right in zip(text, image, strict=True)
        )

    return kernel


def install():
    blocks._get_fused_single_norm_rope_kernel = single_factory
    blocks._get_fused_double_norm_rope_kernel = double_factory
