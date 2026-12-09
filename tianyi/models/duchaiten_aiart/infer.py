"""Generate images with DucHaiten AIart and its recommended Karras sampler."""

from pathlib import Path

from diffusers.pipelines.stable_diffusion_k_diffusion.pipeline_stable_diffusion_k_diffusion import (
    StableDiffusionKDiffusionPipeline,
)

from tianyi.models.eimis_semi_realistic.infer import sample
from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = StableDiffusionKDiffusionPipeline.from_pipe(load_sd(config))
    pipe.sampler = sample
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
