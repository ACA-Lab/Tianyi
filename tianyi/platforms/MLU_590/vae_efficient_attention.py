"""Compute VAE attention with FP16 probability tiles and an FP32 running sum."""

import torch
import triton
import triton.language as tl


@triton.jit
def _online(
    Q,
    K,
    V,
    OUT,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    BQ: tl.constexpr = 32,
    BK: tl.constexpr = 128,
):
    row = tl.program_id(0) * BQ + tl.arange(0, BQ)
    col = tl.arange(0, BK)
    dim = tl.arange(0, D)
    q = tl.load(Q + row[:, None] * D + dim[None, :], row[:, None] < NQ, 0)
    maximum = tl.full((BQ,), float("-inf"), tl.float32)
    denominator = tl.zeros((BQ,), tl.float32)
    output = tl.zeros((BQ, D), tl.float32)
    for start in range(tl.cdiv(NK, BK)):
        idx = start * BK + col
        k = tl.load(K + idx[None, :] * D + dim[:, None], idx[None, :] < NK, 0)
        logits = tl.dot(q, k, out_dtype=tl.float32)
        logits = logits * SCALE
        logits = logits * 1.4426950408889634074
        logits = tl.where(idx[None, :] < NK, logits, float("-inf"))
        updated = tl.maximum(maximum, tl.max(logits, 1))
        rescale = tl.exp2(maximum - updated)
        probability = tl.exp2(logits - updated[:, None])
        denominator = denominator * rescale + tl.sum(probability, 1)
        probability_half = probability.to(tl.float16)
        value = tl.load(V + idx[:, None] * D + dim[None, :], idx[:, None] < NK, 0)
        block_output = tl.dot(probability_half, value, out_dtype=tl.float32)
        output = output * rescale[:, None] + block_output
        maximum = updated
    normalized = output / denominator[:, None]
    tl.store(
        OUT + row[:, None] * D + dim[None, :],
        normalized.to(tl.float16),
        row[:, None] < NQ,
    )


def vae_attention(
    q,
    k,
    v,
    *,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    assert q.dtype == k.dtype == v.dtype == torch.float16
    assert q.device.type == k.device.type == v.device.type == "mlu"
    assert q.ndim == k.ndim == v.ndim == 4 and q.shape[:2] == k.shape[:2] == v.shape[
        :2
    ] == (1, 1)
    assert q.shape[-1] == k.shape[-1] == v.shape[-1] == 512
    assert attn_mask is None and dropout_p == 0.0 and not is_causal and not enable_gqa
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    nq, nk = q.shape[-2], k.shape[-2]
    assert k.shape[-2] == v.shape[-2]
    out = torch.empty_like(q)
    _online[(triton.cdiv(nq, 32),)](
        q,
        k,
        v,
        out,
        nq,
        nk,
        512,
        512**-0.5 if scale is None else scale,
        num_warps=4,
        num_stages=1,
    )
    return out
