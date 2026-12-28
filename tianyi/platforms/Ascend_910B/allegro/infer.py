"""Generate 88-frame Allegro videos on one Ascend 910B."""

from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.allegro import pipeline_allegro
from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler

from tianyi.models.allegro import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.allegro_video import load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


@lru_cache(maxsize=1)
def sequence(generator):
    # Each request gets a fresh generator, even when two prompts use the same seed.
    return PhiloxNoise(generator.initial_seed())


def draw(shape, *, generator, device, dtype):
    return sequence(generator)(shape, device=device, dtype=dtype)


def main():
    use_fp32()
    torch.set_num_threads(8)
    config = Path(infer.__file__).with_name("config.json")
    with (
        patch.object(pipeline_allegro, "randn_tensor", draw),
        patch.object(euler, "randn_tensor", draw),
    ):
        run_cli(
            load_pipeline,
            config,
            device="npu:0",
            placement_override="resident",
            generator_device="cpu",
        )


if __name__ == "__main__":
    main()
