"""Apply complex128 rotary tables to BF16 activations with FP32 arithmetic."""

import torch


def _parts(value):
    # A BF16 input times the upper 16 significant bits fits exactly in FP32.
    high = ((value.float().view(torch.int32) + 128) & -256).view(torch.float32)
    return high, (value - high.double()).float()


def split_table(freqs, device):
    cos, sin = torch.view_as_real(freqs).unbind(-1)
    return tuple(part.contiguous().to(device) for part in (*_parts(cos), *_parts(sin)))


def _combine(a, b, cos, cos_tail, sin, sin_tail):
    x, y = a * cos, b * sin
    total = x + y
    delta = total - x
    error = (x - (total - delta)) + (y - delta)
    return total + (error + (a * cos_tail + b * sin_tail))


def rotate(x, freqs):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    real = _combine(a, -b, *freqs)
    imag = _combine(b, a, *freqs)
    return torch.stack((real, imag), -1).flatten(-2)
