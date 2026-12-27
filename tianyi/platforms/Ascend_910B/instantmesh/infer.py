"""Generate the InstantMesh views and mesh on one 910B."""

from itertools import count
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from diffusers.schedulers import scheduling_euler_ancestral_discrete

from tianyi.models.instantmesh import infer

from ..cpu_noise import cpu_noise, start_generator
from ..device import use_fp32
from ..noise import sfu_noise


def generate_views(pipe, image, seed, steps):
    # Zero123++ samples the VAE and reference noise from the device RNG.
    reference = torch.Generator().manual_seed(seed)
    draws = count()

    def condition(shape, *, device, dtype, **kwargs):
        return sfu_noise(
            shape, generator=reference, counter=next(draws), device=device, dtype=dtype
        )

    def like(latent):
        return condition(latent.shape, device=latent.device, dtype=latent.dtype)

    # The initial latent and Euler updates share a separate CPU generator.
    def sample(shape, *, generator, device, dtype, **kwargs):
        return cpu_noise(worker, generator, shape, dtype).to(device)

    with (
        start_generator() as worker,
        patch.object(vae, "randn_tensor", condition),
        patch.object(torch, "randn_like", like),
        patch.object(pipeline_stable_diffusion, "randn_tensor", sample),
        patch.object(scheduling_euler_ancestral_discrete, "randn_tensor", sample),
    ):
        return infer.generate_views(pipe, image, seed, steps)


def run(main):
    use_fp32()
    main(device="npu:0", view_generator=generate_views)


if __name__ == "__main__":
    run(infer.main)
