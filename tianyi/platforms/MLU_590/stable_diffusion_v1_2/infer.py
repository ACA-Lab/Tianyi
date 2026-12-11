"""Generate images with Stable Diffusion v1.2 on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/stable_diffusion_v1_2/config.json"
)


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    values = normal_noise(seed % 2**64, 0, 16_384).astype("<f2").reshape(1, 4, 64, 64)
    latents = torch.from_numpy(values).to(generator_device)
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


def main():
    for module in ("deepspeed", "xformers", "transformer_engine", "flash_attn"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion import load_pipeline

    torch.set_num_threads(4)
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
