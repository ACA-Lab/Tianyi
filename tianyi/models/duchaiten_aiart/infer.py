"""Generate images with DucHaiten AIart and DPM++ 2S Ancestral Karras."""

from functools import partial
from pathlib import Path

import torch
from diffusers.pipelines.stable_diffusion_k_diffusion.pipeline_stable_diffusion_k_diffusion import (
    StableDiffusionKDiffusionPipeline,
)

from tianyi.models.eimis_semi_realistic.infer import sample
from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device):
    pipe = load_sd(config, device=device)
    pipe = StableDiffusionKDiffusionPipeline.from_pipe(pipe, torch_dtype=torch.float32)
    pipe.sampler = sample
    return pipe


def main(device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
