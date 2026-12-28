"""Run PRX 1024 with the A100 position grid and initial noise."""

import torch

from tianyi.models.prx_1024_t2i_beta import infer
from tianyi.platforms.Ascend_910B.noise import sfu_noise
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_pipeline(config, *, device):
    pipe = infer.load_pipeline(config, device=device)
    embedding = pipe.transformer.pe_embedder

    # Both image axes share the same frequencies. Compute them once on CPU
    # to keep the FP64 intermediates used by PRX.
    side = (
        config["default_sample_size"]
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


def draw(seed, height, width):
    latents = sfu_noise(
        (1, 16, height // 8, width // 8),
        generator=torch.Generator().manual_seed(seed),
        device="cpu",
        dtype=torch.bfloat16,
    )
    # Preserve positive zero when the Box-Muller radius vanishes.
    return latents.add_(0.0)


if __name__ == "__main__":
    main("prx_1024_t2i_beta", load_pipeline, draw=draw)
