"""Border sampling and Fourier features for the CoTracker point grid."""

import torch


def split(x):
    h = (x.contiguous().view(torch.int32) & -4096).view(torch.float32)
    return h, x - h


def fused(s, x, y):
    # FP32 product and sum residuals. Retain the four corners' original ordering.
    p = x * y
    a, b = split(x)
    c, d = split(y)
    lo = b * d - (((p - a * c) - b * c) - a * d)
    z = s + p
    t = z - s
    rem = (s - (z - t)) + (p - t)
    return z + (rem + lo)


def sample_video(x, q, align_corners=True, op=fused):
    assert x.dtype == q.dtype == torch.float32 and x.device.type == "mlu"
    assert (
        align_corners
        and q.shape[0:2] == (1, 1)
        and q.size(-2) == 1
        and (q[..., 0] == 0).all()
    )
    h, w = x.shape[-2:]
    uv = q[0, 0, :, 0, 1:]
    norm = (uv * uv.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1).clamp(-1, 1)
    pos = (norm + 1) * uv.new_tensor([(w - 1) / 2, (h - 1) / 2])
    ij = pos.floor()
    dx, dy = (pos - ij).unbind(-1)
    i, j = ij.long().unbind(-1)
    r = (i + 1).clamp_max(w - 1)
    b = (j + 1).clamp_max(h - 1)
    f = x[0, :, 0]
    v = f[:, j, i] * ((1 - dx) * (1 - dy))
    v = op(v, f[:, j, r], dx * (1 - dy))
    v = op(v, f[:, b, i], (1 - dx) * dy)
    v = op(v, f[:, b, r], dx * dy)
    return v[None, :, None, :, None]


def sample_plane(x, q, align_corners=True, padding_mode="border"):
    assert (
        x.dtype == q.dtype == torch.float32
        and x.device.type == "mlu"
        and align_corners
        and padding_mode == "border"
    )
    n, c, h, w = x.shape
    norm = (q * q.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1).clamp(-1, 1)
    pos = (norm + 1) * q.new_tensor([(w - 1) / 2, (h - 1) / 2])
    ij = pos.floor()
    dx, dy = (pos - ij).unbind(-1)
    dx = dx[:, None]
    dy = dy[:, None]
    i, j = ij.long().unbind(-1)
    r = (i + 1).clamp_max(w - 1)
    b = (j + 1).clamp_max(h - 1)
    f = x.reshape(n, c, h * w)

    def take(u, v):
        return torch.gather(
            f, 2, (v * w + u).reshape(n, 1, -1).expand(-1, c, -1)
        ).reshape(n, c, *i.shape[1:])

    z = take(i, j) * ((1 - dx) * (1 - dy))
    z = fused(z, take(r, j), dx * (1 - dy))
    z = fused(z, take(i, b), (1 - dx) * dy)
    return fused(z, take(r, b), dx * dy)


# Reduce the phase to a quadrant before evaluating the two FP32 polynomials.
def sincos(x):
    q = (x * 0.6366197466850281).round()
    r = torch.addcmul(x, q, torch.full_like(q, -1.5703125))
    r = torch.addcmul(r, q, torch.full_like(q, -0.0004837512969970703125))
    r = torch.addcmul(r, q, torch.full_like(r, -7.549789415861596e-08))
    r = torch.addcmul(r, q, torch.full_like(r, -5.390302953474238e-15))
    s = r * r

    def poly(a, b):
        return torch.addcmul(torch.full_like(r, b), a, s)

    sin = poly(torch.full_like(r, -0.00019574658654164523), 0.00833270326256752)
    sin = poly(sin, -0.16666662693023682)
    sin = torch.addcmul(r, sin, s * r)
    cos = poly(torch.full_like(r, 2.4279579520225525e-05), -0.0013887860113754869)
    cos = poly(cos, 0.041666727513074875)
    cos = poly(cos, -0.4999999701976776)
    cos = poly(cos, 1.0)
    quadrant = q - 4 * (q * 0.25).floor()
    odd = (quadrant == 1) | (quadrant == 3)
    a = torch.where(odd, cos, sin)
    b = torch.where(odd, sin, cos)
    return torch.cat(
        [
            torch.where((quadrant == 1) | (quadrant == 2), -b, b),
            torch.where(quadrant >= 2, -a, a),
        ],
        -1,
    )


def get_2d_embedding(xy, C, cat_coords=True):
    assert xy.dtype == torch.float32 and xy.ndim == 3 and xy.size(-1) == 2 and C == 64
    a = xy.cpu().unsqueeze(-1) * (
        torch.arange(0, C, 2, dtype=torch.float32) * (1000.0 / C)
    )
    c, s = sincos(a).chunk(2, -1)
    pe = torch.stack([s, c], -1).flatten(2)
    if cat_coords:
        pe = torch.cat([xy.cpu(), pe], -1)
    return pe.to(xy.device)
