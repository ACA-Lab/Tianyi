"""Keep the encoder layouts and denoising arithmetic used by AniDoc."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from diffusers.models import embeddings

from .euler import AniDocEuler
from .reference import use_denoising_activations


def continuous_embedding(timesteps, *args, **kwargs):
    return timestep_embedding(timesteps.cpu(), *args, **kwargs).to(timesteps.device)


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    if input.dtype == torch.float16:
        eps = torch.tensor(eps, dtype=input.dtype, device="cpu").item()
    return native_norm(input, num_groups, weight, bias, eps)


def encoder_norm(input, *args, **kwargs):
    # Only the FP32 VAE encoder uses contiguous NCHW statistics.
    return native_norm(input.contiguous(), *args, **kwargs)


native_norm = F.group_norm
timestep_embedding = embeddings.get_timestep_embedding


@contextmanager
def denoising(pipe):
    pipe.scheduler = AniDocEuler.from_config(pipe.scheduler.config)
    with (
        patch.object(embeddings, "get_timestep_embedding", continuous_embedding),
        patch.object(F, "group_norm", group_norm),
        use_denoising_activations(),
    ):
        yield
