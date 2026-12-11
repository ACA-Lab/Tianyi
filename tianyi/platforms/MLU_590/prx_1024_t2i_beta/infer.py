"""Generate images with Photoroom PRX 1024 T2I Beta on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.prx_1024_t2i_beta.noise import initial_latents

CONFIG = Path(__file__).resolve().parents[3] / "models/prx_1024_t2i_beta/config.json"


def load(config):
    from diffusers.models.transformers.transformer_prx import PRXEmbedND

    from tianyi.models.prx_1024_t2i_beta.infer import load_pipeline

    torch.mlu.set_device(0)
    set_precision()
    original_rope = PRXEmbedND.rope

    def rope(self, pos, dim, theta):
        if pos.device.type == "mlu":
            return original_rope(self, pos.cpu(), dim, theta).to(pos.device)
        return original_rope(self, pos, dim, theta)

    PRXEmbedND.rope = rope
    return load_pipeline(config, device="mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    noise = initial_latents(seed % 2**64, generator_device)
    return pipe(prompt=prompt, latents=noise, **sampling).images[0]


if __name__ == "__main__":
    sys.modules["transformer_engine"] = None
    run_cli(
        load,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
