"""Compute SD and SDXL timestep embeddings with A100 frequencies on MLU590."""

import hashlib
from functools import partial

import torch

from tianyi.platforms.MLU_590.a100_noise import cache_directory

FREQUENCY_SHA256 = {
    256: "a3170d1e445f61eb399ada775bf317790582eaf50a8638ebaac0f0428383fc2f",
    320: "d4774e435f071b43fcec87b71dfcfcf494974169284a9db48f49f895ab5c314b",
}


def timestep_frequencies(width):
    raw = (cache_directory() / f"freq{width}.f32").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FREQUENCY_SHA256[width]:
        raise ValueError(
            "Rebuild the timestep frequencies with scripts.build_mlu590_sincos"
        )
    return torch.frombuffer(bytearray(raw), dtype=torch.float32)


def use_timestep_embedding(module):
    frequencies = timestep_frequencies(module.num_channels).to("mlu:0")
    module.forward = partial(time_embedding, frequencies)


def time_embedding(frequencies, timesteps):
    angles = timesteps[:, None].float() * frequencies
    # Reduce by pi/2 in parts to keep the low bits of large timesteps.
    q = (angles * 0.6366197466850281).round()
    r = (angles - q * 1.5703125) - q * 0.0004837512969970703125
    r = torch.addcmul(r, q, torch.full_like(r, -7.549789415861596e-08))
    r = torch.addcmul(r, q, torch.full_like(r, -5.390302953474238e-15))
    square = r * r

    def polynomial(value, coefficient):
        return torch.addcmul(torch.full_like(r, coefficient), value, square)

    sin = polynomial(torch.full_like(r, -0.00019574658654164523), 0.00833270326256752)
    sin = polynomial(sin, -0.16666662693023682)
    sin = torch.addcmul(r, sin, square * r)
    cos = polynomial(torch.full_like(r, 2.4279579520225525e-05), -0.0013887860113754869)
    cos = polynomial(cos, 0.041666727513074875)
    cos = polynomial(cos, -0.4999999701976776)
    cos = polynomial(cos, 1.0)

    quadrant = q - 4 * (q * 0.25).floor()
    odd = (quadrant == 1) | (quadrant == 3)
    sine = torch.where(odd, cos, sin)
    cosine = torch.where(odd, sin, cos)
    cosine = torch.where((quadrant == 1) | (quadrant == 2), -cosine, cosine)
    sine = torch.where(quadrant >= 2, -sine, sine)
    return torch.cat([cosine, sine], dim=-1)
