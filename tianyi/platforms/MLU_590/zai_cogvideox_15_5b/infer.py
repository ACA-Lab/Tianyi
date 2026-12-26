"""Generate 81-frame CogVideoX1.5-5B clips on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/zai_cogvideox_15_5b/config.json"


def load_pipeline(config):
    from tianyi.platforms.MLU_590.zai_cogvideox_5b.infer import (
        load_pipeline as load_cogvideo,
    )

    pipe = load_cogvideo(config)
    prepare = pipe.prepare_latents

    def initial_latents(
        batch, channels, frames, height, width, dtype, device, generator, latents=None
    ):
        native = prepare(
            batch, channels, frames, height, width, dtype, device, generator, latents
        )
        if latents is not None:
            return native
        noise, _ = normal_noise(generator.initial_seed(), native.numel())
        # DDIM starts at sigma 1. Multiplying again on MLU can change negative zero.
        return torch.from_numpy(noise).reshape(native.shape).to(dtype).to(device)

    pipe.prepare_latents = initial_latents
    return pipe


if __name__ == "__main__":
    for backend in (
        "deepspeed",
        "transformer_engine",
        "xformers",
        "flash_attn",
        "bitsandbytes",
        "peft",
    ):
        sys.modules[backend] = None
    torch.set_num_threads(8)
    set_precision()
    run_cli(
        load_pipeline,
        CONFIG,
        placement_override="resident",
        resident_device="mlu:0",
        generator_device="mlu:0",
    )
