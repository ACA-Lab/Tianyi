"""Generate 49-frame videos with URSA-0.6B-FSQ320 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/ursa_06b_fsq320/config.json"


def load_pipeline(config):
    from tianyi.models.ursa import load_ursa

    pipe = load_ursa(config)
    prepare = pipe.prepare_latents

    def initial_tokens(**kwargs):
        # Keep the native generator at the offset expected by the first scheduler step.
        tokens = prepare(**kwargs)
        seed = kwargs["generator"].initial_seed()
        words = philox_words(seed, 0, tokens.numel())[0]
        ids = (words % pipe.scheduler.codebook_size).astype("int64")
        return tokens.copy_(torch.from_numpy(ids).view_as(tokens))

    pipe.prepare_latents = initial_tokens
    return pipe


if __name__ == "__main__":
    for backend in (
        "deepspeed",
        "flash_attn",
        "peft",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[backend] = None
    torch.set_num_threads(8)
    set_precision()
    run_cli(load_pipeline, CONFIG, resident_device="mlu:0", generator_device="mlu:0")
