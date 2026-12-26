"""Generate images with NAI Anime v1 Full on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import (
    apply_fp16_bias,
    generate_with_a100_latents,
    prepare_runtime,
)

CONFIG = Path(__file__).resolve().parents[3] / "models/nai_anime_v1_full/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models import nai_anime

    torch.set_num_threads(4)
    pipe = nai_anime.load_pipeline(config, device="mlu:0")
    use_fp16_group_norm(pipe.unet)
    use_fp16_group_norm(pipe.vae)
    return apply_fp16_bias(pipe)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate_with_a100_latents,
        sampling_overrides={"generator_device": "mlu:0"},
    )
