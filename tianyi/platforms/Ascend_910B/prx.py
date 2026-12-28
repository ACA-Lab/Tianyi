"""Position tables and BF16 noise shared by PRX and PRXPixel."""

import torch

from tianyi.platforms.Ascend_910B.noise import sfu_noise


def cache_positions(pipe, device):
    embedding = pipe.transformer.pe_embedder

    # Both image axes share the same frequencies. Compute them once on CPU
    # to keep the FP64 intermediates used by PRX.
    side = (
        pipe.config.default_sample_size
        // pipe.vae_scale_factor
        // pipe.transformer.patch_size
    )
    positions = torch.arange(side, dtype=torch.float32).unsqueeze(0)
    table = embedding.rope(positions, embedding.axes_dim[0], embedding.theta)[0].to(
        device
    )

    def lookup(positions, dim, theta):
        rows = table.index_select(0, positions.long().flatten())
        return rows.reshape(*positions.shape, dim // 2, 2, 2)

    embedding.rope = lookup
    return pipe


def initial_noise(seed, shape):
    latents = sfu_noise(
        shape,
        generator=torch.Generator().manual_seed(seed),
        device="cpu",
        dtype=torch.bfloat16,
    )
    # Preserve positive zero when the Box-Muller radius vanishes.
    return latents.add_(0.0)
