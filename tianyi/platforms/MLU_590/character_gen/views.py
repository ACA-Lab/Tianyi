"""Generate the four views with CharacterGen's reference attention."""

import sys

import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def initial_latents(generator):
    # One draw covers all four 512 × 768 views in the VAE latent space.
    native = torch.randn((1, 4, 4, 96, 64), generator=generator, device="mlu")
    values = normal_noise(generator.initial_seed(), 0, native.numel())
    return torch.from_numpy(values.reshape(native.shape)).to(native)


if __name__ == "__main__":
    sys.modules.update(deepspeed=None, transformer_engine=None)
    set_precision()
    from tianyi.models.character_gen.views import main

    main(device="mlu", latents=initial_latents)
