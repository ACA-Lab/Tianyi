"""Triton kernels for SANA projections and the first self-attention block."""

import torch
import triton
import triton.language as tl


@triton.jit
def _exp(x):
    return x.to(tl.int32, bitcast=True) & 0x7F800000


@triton.jit
def _matmul(
    X,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BATCH: tl.constexpr,
    ROUND: tl.constexpr,
):
    if BATCH:
        u = tl.program_id(0)
        head_id = u // ((M // BM) * (N // BN))
        pid = u % ((M // BM) * (N // BN))
        X = X + head_id * M * K
        W = W + head_id * N * K
        Y = Y + head_id * M * N
    else:
        pid = tl.program_id(0)
    r = pid // (N // BN) * BM + tl.arange(0, BM)
    c = pid % (N // BN) * BN + tl.arange(0, BN)
    t = tl.arange(0, 8)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    # Align eight products to one exponent and truncate the accumulator toward zero.
    for g in range(K // 8):
        x = tl.load(X + (8 * g + t[:, None]) * M + r[None, :]).to(tl.float32)
        w = tl.load(W + (8 * g + t[:, None]) * N + c[None, :]).to(tl.float32)
        p = x[:, :, None] * w[:, None, :]
        e = tl.maximum(
            tl.max((_exp(x)[:, :, None] - (127 << 23)) + _exp(w)[:, None, :], 0),
            tl.maximum(_exp(acc), 47 << 23),
        )
        s = ((139 << 23) - e + (139 << 23)).to(tl.float32, bitcast=True)
        z = (acc * s).to(tl.int32) + tl.sum((p * s[None, :, :]).to(tl.int32), 0)
        f = z.to(tl.float32)
        away = (tl.abs(f.to(tl.int32)) > tl.abs(z)).to(tl.int32)
        h = (f.to(tl.int32, bitcast=True) - away).to(tl.float32, bitcast=True)
        acc = h * (e - (24 << 23)).to(tl.float32, bitcast=True)
    if ROUND:
        tl.store(Y + r[:, None] * N + c[None, :], acc.to(tl.bfloat16))
    else:
        tl.store(Y + r[:, None] * N + c[None, :], acc)


def multiply(x, weight, out):
    rows, cols = out.shape[-2:]
    batch = out.ndim == 4
    heads = out.size(1) if batch else 1
    grid = (heads * (rows // 32) * (cols // 64),)
    _matmul[grid](
        x,
        weight,
        out,
        rows,
        cols,
        x.size(-2),
        32,
        64,
        batch,
        out.dtype == torch.bfloat16,
        num_warps=1,
        num_stages=1,
    )
    return out


@triton.jit
def _ordered(A, B, Y, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    head = pid // (N // BN)
    j = pid % (N // BN) * BN + tl.arange(0, BN)
    i = tl.arange(0, 64)
    acc = tl.full((64, BN), 0.0, tl.float32)
    for t in range(K):
        x = tl.load(A + (head * K + t) * 33 + i, mask=i < 33, other=0.0)
        y = tl.load(B + (head * K + t) * N + j)
        acc = tl.fma(x[:, None], y[None, :], acc)
    tl.store(Y + (head * N + j[None, :]) * 33 + i[:, None], acc, mask=i[:, None] < 33)


@triton.jit
def _seq(A, B, Y, N: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    head = pid // (N // BN)
    j = pid % (N // BN) * BN + tl.arange(0, BN)
    i = tl.arange(0, 64)
    acc = tl.full((64, BN), 0.0, tl.float32)
    for t in range(32):
        x = tl.load(A + (head * 32 + t) * 33 + i, mask=i < 33, other=0.0)
        y = tl.load(B + (head * 32 + t) * N + j)
        a = tl.where(j[None, :] < N, x[:, None], 0.0)
        b = tl.where(i[:, None] < 33, y[None, :], 0.0)
        acc = tl.fma(a, b, acc)
    tl.store(Y + (head * N + j[None, :]) * 33 + i[:, None], acc, mask=i[:, None] < 33)


def ordered(a, b):
    h, k, c = a.shape
    n = b.shape[-1]
    assert (
        c == 33
        and b.shape == (h, k, n)
        and n % 32 == 0
        and a.dtype == b.dtype == torch.float32
    )
    out = a.new_empty((h, n, 33))
    # Keep the 32-term product unfused after the ordered 1024-term reduction.
    if k == 32:
        _seq[(h * (n // 32),)](
            a.contiguous(),
            b.contiguous(),
            out,
            n,
            32,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
    else:
        _ordered[(h * (n // 32),)](
            a.contiguous(), b.contiguous(), out, k, n, 32, num_warps=1, num_stages=1
        )
    return out


@triton.jit
def _halves(x, H: tl.constexpr):
    # First reduce the four 32-lane warps independently. Then reduce their leaders.
    if H >= 4:
        return tl.split(tl.trans(tl.reshape(x, (4, 2, H // 4)), 0, 2, 1).reshape(H, 2))
    else:
        return tl.split(tl.trans(tl.reshape(x, (2, H)), 1, 0))


@triton.jit
def _merge(m, v, n, H: tl.constexpr):
    a, b = _halves(m, H)
    va, vb = _halves(v, H)
    na, nb = _halves(n, H)
    total = na + nb
    ia = na / total
    ib = nb / total
    d = b - a
    return tl.fma(b, ib, a * ia), tl.fma(d * d * na, ib, va + vb), total


@triton.jit
def _ln(X, Y):
    row = tl.program_id(0)
    i = tl.arange(0, 128)
    mean = tl.full((128,), 0.0, tl.float32)
    var = tl.full((128,), 0.0, tl.float32)
    for t in tl.static_range(20):
        pos = i * 4 + (t // 4) * 512 + t % 4
        x = tl.load(X + row * 2240 + pos, mask=pos < 2240, other=0.0).to(tl.float32)
        delta = x - mean
        nm = tl.fma(delta, tl.full((128,), 1.0 / (t + 1), tl.float32), mean)
        var = tl.where(pos < 2240, tl.fma(delta, x - nm, var), var)
        mean = tl.where(pos < 2240, nm, mean)
    n = tl.where(i < 48, 20.0, 16.0)
    m1, v1, n1 = _merge(mean, var, n, 64)
    m2, v2, n2 = _merge(m1, v1, n1, 32)
    m3, v3, n3 = _merge(m2, v2, n2, 16)
    m4, v4, n4 = _merge(m3, v3, n3, 8)
    m5, v5, n5 = _merge(m4, v4, n4, 4)
    m6, v6, n6 = _merge(m5, v5, n5, 2)
    m7, v7, n7 = _merge(m6, v6, n6, 1)
    j = tl.arange(0, 4096)
    a = tl.load(X + row * 2240 + j, mask=j < 2240, other=0.0).to(tl.float32)
    inv = tl.rsqrt(v7 / 2240.0 + 1.0e-6)
    tl.store(Y + row * 2240 + j, ((a - m7) * inv).to(tl.bfloat16), mask=j < 2240)


def norm(x):
    out = torch.empty_like(x.contiguous())
    _ln[(x.numel() // 2240,)](
        x.contiguous(), out, num_warps=1, num_stages=1, enable_fp_fusion=False
    )
    return out
