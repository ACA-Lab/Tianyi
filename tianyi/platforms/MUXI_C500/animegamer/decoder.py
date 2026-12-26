"""Match SAT's FP32 sampler and FP16 timestep embeddings on MetaX C500."""

import math
from functools import lru_cache
from itertools import count

import numpy as np
import torch

from tianyi.platforms.MUXI_C500._philox import philox_words
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import fma, radius


@lru_cache
def table(name):
    with np.load("/assets/animegamer.npz") as tables:
        return tables[name]


@lru_cache
def embeddings(device):
    return torch.from_numpy(table("time")).to(device)


def time_embedding(timesteps):
    return embeddings(timesteps.device).index_select(0, timesteps.long())


def schedule_sqrt(alpha):
    values = alpha.cpu().numpy()
    roots = np.sqrt(values.astype(np.float64)).astype(np.float32)
    if len(values) == 1000:
        # SAT builds the training schedule on CPU and the short schedule on GPU.
        indices = (values.view(np.int32) - (126 << 23)) & ((1 << 24) - 1)
        roots.view(np.int32)[:] += table("sqrt")[indices]
    return torch.from_numpy(roots).to(alpha.device)


def sine(index):
    quadrant = 1 << 23
    position = index % quadrant
    folded = np.where(index & quadrant, quadrant - 1 - position, position)
    value = table("phase")[folded]
    return np.where(index & (2 * quadrant), -value, value)


def normal(seed, offset, size):
    # SAT draws two values per thread on a full A100 grid for the video latent.
    x, y = philox_words(seed, offset, 108 * 2048)
    scale = np.float32(2**-32)
    r = radius(x.astype(np.float32) * scale + scale / 2)
    turn = np.float32(2 * math.pi * scale)
    angle = fma(y.astype(np.float32), turn, turn / 2)
    cycles = angle.astype(np.float64) * np.float32(1 / (2 * math.pi))
    index = (cycles * (1 << 25)).astype(np.int32)
    index[index >= 1 << 24] &= ~1
    return np.concatenate((r * sine(index), r * sine(index + (1 << 23))))[:size]


offsets = count(0, 4)


def noise_like(latent):
    # Advance the native stream once and reproduce the same draw with CUDA rounding.
    torch.randn_like(latent)
    values = normal(torch.cuda.initial_seed(), next(offsets), latent.numel())
    return torch.from_numpy(values).view_as(latent).to(latent.device)


def expm1(x):
    if x == -math.inf:
        return np.float32(-1)
    # Reduce by log(2) in two parts before evaluating the FP32 polynomial.
    k = (
        round(np.float32(x * np.float32(math.log2(math.e))))
        if abs(x) >= np.float32(0.41)
        else 0
    )
    t = fma(-k, 0.693145751953125, x)
    t = fma(-k, np.float32(1.428606765330187e-6), t)
    p = np.float32(0.0013879507314413786)
    for term in (
        0.00838241260498762,
        0.04166783019900322,
        0.16666397452354431,
        0.4999999403953552,
    ):
        p = fma(t, p, np.float32(term))
    scale = np.float32(2.0**k)
    return fma(scale, fma(t, t * p, t), scale - np.float32(1))


def exp(x):
    if x == -math.inf:
        return np.float32(0)
    k = math.floor(x * math.log2(math.e))
    t = fma(
        x, np.float32(1.925963033500011e-8), fma(x, np.float32(math.log2(math.e)), -k)
    )
    offset = table("exp2")[t.view(np.int32) - (122 << 23)]
    value = np.float32(2.0 ** float(t)).view(np.int32) + offset
    return np.float32(2.0**k) * value.view(np.float32)


def log_snr(alpha):
    power = alpha.cpu().square()
    return (power / (1 - power)).sqrt().log()


def coefficients(alpha, next_alpha, previous_alpha):
    x, y = alpha.cpu(), next_alpha.cpu()
    h = log_snr(y) - log_snr(x)
    factors = [
        ((1 - y**2) / (1 - x**2)).sqrt() * float(exp(-h.item())),
        float(expm1(-2 * h.item())) * y,
    ]
    if previous_alpha is not None:
        ratio = (log_snr(x) - log_snr(previous_alpha)) / h
        factors.extend([1 + 1 / (2 * ratio), 1 / (2 * ratio)])
    sigma = np.float32(math.sqrt((1 - y**2).item()))
    noise = sigma * np.float32(math.sqrt(float(np.float32(1) - exp(-2 * h.item()))))
    return [v.to(alpha.device) for v in factors], torch.full_like(alpha, float(noise))
