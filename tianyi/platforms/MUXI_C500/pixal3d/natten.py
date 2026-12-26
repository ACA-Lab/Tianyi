"""FP32 neighborhood attention for the NAF upsampler."""

import torch


def axis(n, k, d, device):
    assert k > 0 and k % 2 and d >= 1 and n >= k * d
    t = torch.arange(n, device=device)
    phase = t % d
    last = (n - 1 - phase) // d + 1 - k
    start = torch.minimum((t // d - k // 2).clamp_min(0), last)
    return (start[:, None] + torch.arange(k, device=device)) * d + phase[:, None]


def _compute(a, b, kernel_size, dilation, av):
    assert a.dtype == b.dtype == torch.float32 and a.device == b.device
    B, N, H, W, D = b.shape
    assert a.shape[:-1] == b.shape[:-1]
    ky, kx = kernel_size
    K = ky * kx
    assert a.size(-1) == (K if av else D)
    yy = axis(H, ky, dilation[0], a.device)
    xx = axis(W, kx, dilation[1], a.device)
    out = b.new_empty((B, N, H * W, D if av else K))
    for i in range(B):
        for j in range(N):
            x = a[i, j].reshape(H * W, -1)
            y = b[i, j].reshape(H * W, D)
            for lo in range(0, H * W, 1024):
                p = torch.arange(lo, min(lo + 1024, H * W), device=a.device)
                idx = yy[p // W, :, None] * W + xx[p % W, None, :]
                z = y[idx.reshape(-1)].reshape(-1, K, D)
                t = x[lo : lo + 1024]
                out[i, j, lo : lo + 1024] = (
                    (t.unsqueeze(-1) * z).sum(1) if av else (t.unsqueeze(1) * z).sum(2)
                )
    return out.view(B, N, H, W, -1)


def na2d_qk(query, key, kernel_size, dilation):
    return _compute(query, key, kernel_size, dilation, False)


def na2d_av(attention, value, kernel_size, dilation):
    return _compute(attention, value, kernel_size, dilation, True)
