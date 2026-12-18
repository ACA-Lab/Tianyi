"""Generate images with PixArt-Sigma 900M on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents

CONFIG = Path(__file__).resolve().parents[3] / "models/pixart_sigma_900m/config.json"


def load_model(config):
    for module in ("apex", "deepspeed", "transformer_engine"):
        sys.modules[module] = None

    from diffusers import DPMSolverMultistepScheduler, PixArtSigmaPipeline
    from diffusers.utils import import_utils

    from tianyi.models.pixart import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    import_utils._xformers_available = False
    set_precision()
    return load_pipeline(
        config,
        pipeline_class=PixArtSigmaPipeline,
        scheduler_class=DPMSolverMultistepScheduler,
        device="mlu:0",
    )


def generate(pipe, prompt, *, seed, generator_device, **sampling):
    import torch

    generator = torch.Generator(device="mlu:0").manual_seed(seed)
    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.transformer.config.in_channels,
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    latents = draw_fp16_latents(
        shape, generator=generator, device="mlu:0", dtype=torch.float16
    )
    with torch.inference_mode():
        return pipe(
            prompt=prompt, generator=generator, latents=latents, **sampling
        ).images[0]


if __name__ == "__main__":
    run_cli(load_model, CONFIG, __doc__, generate=generate)
