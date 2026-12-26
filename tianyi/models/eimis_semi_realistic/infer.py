"""Generate a semi-realistic illustration with EimisSemiRealistic v1.0."""

from functools import partial
from pathlib import Path

import torch
from diffusers.pipelines.stable_diffusion_k_diffusion.pipeline_stable_diffusion_k_diffusion import (
    StableDiffusionKDiffusionPipeline,
)
from diffusers.utils.torch_utils import randn_tensor
from k_diffusion.sampling import sample_dpmpp_2s_ancestral

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def sample(model, latents, sigmas, *, generator):
    def noise(_sigma, _sigma_next):
        return randn_tensor(
            latents.shape,
            generator=generator,
            device=latents.device,
            dtype=latents.dtype,
        )

    return sample_dpmpp_2s_ancestral(model, latents, sigmas, noise_sampler=noise)


def load_pipeline(config, *, device="cuda:0"):
    pipe = load_sd15_single_file(config, device=device, upcast_vae=False)
    pipe = StableDiffusionKDiffusionPipeline.from_pipe(pipe, torch_dtype=torch.float32)
    pipe.sampler = sample
    return pipe


def main(*, device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
