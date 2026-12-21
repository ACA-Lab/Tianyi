"""Packed affine GEMM. U32 words are passed by bit view through signed int32."""

import torch
import triton
import triton.language as tl


@triton.jit
def _packed_dot(
    X, W, S, B, Y, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr, Q: tl.constexpr
):
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    j = tl.arange(0, G)
    lanes = 32 // Q
    acc = tl.zeros((64, 64), tl.float32)
    for g in range(K // G):
        k = g * G + j
        x = tl.load(X + m[:, None] * K + k[None, :])
        word = tl.load(W + n[:, None] * (K // lanes) + (k[None, :] // lanes))
        code = (word >> ((j[None, :] % lanes) * Q)) & ((1 << Q) - 1)
        s = tl.load(S + n * (K // G) + g)
        b = tl.load(B + n * (K // G) + g)
        w = (
            code.to(tl.float32) * s[:, None].to(tl.float32) + b[:, None].to(tl.float32)
        ).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16))


def qmm(x, w, s, b, *, bits, group_size):
    k, n = x.shape[-1], w.shape[0]
    m = x.numel() // k
    assert (bits, group_size) in ((4, 64), (2, 128))
    assert x.dtype == s.dtype == b.dtype == torch.bfloat16 and w.dtype == torch.int32
    assert all(t.device == x.device and t.is_contiguous() for t in (w, s, b))
    assert w.shape == (n, k * bits // 32) and s.shape == b.shape == (n, k // group_size)
    assert x.device.type == "mlu" and m % 64 == n % 64 == k % group_size == 0
    y = x.new_empty((*x.shape[:-1], n))
    _packed_dot[(m // 64, n // 64)](x.contiguous(), w, s, b, y, n, k, group_size, bits)
    return y
