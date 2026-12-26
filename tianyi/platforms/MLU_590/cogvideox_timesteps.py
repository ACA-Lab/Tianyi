"""Use A100 frequencies for CogVideoX timestep embeddings."""

import hashlib
from functools import partial

import numpy as np
import torch

from tianyi.platforms.MLU_590.a100_noise import cache_directory


def timestep_embedding(frequencies, timesteps):
    angles = timesteps.cpu().float().numpy()[:, None] * frequencies
    angles = angles.astype(np.float64)
    values = np.concatenate((np.cos(angles), np.sin(angles)), axis=1)
    return torch.from_numpy(values.astype(np.float32)).to(timesteps.device)


def set_time_projection(layer, expected_sha256):
    path = cache_directory() / f"freq{layer.num_channels}.f32"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(
            f"Rebuild {path.name} with python3 -m scripts.build_mlu590_sincos"
        )
    layer.forward = partial(timestep_embedding, np.frombuffer(raw, dtype="<f4"))
