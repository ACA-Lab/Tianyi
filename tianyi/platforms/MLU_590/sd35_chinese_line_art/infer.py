"""Generate Chinese line art on MLU590 with the SD3.5 Large LoRA."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    # Use the same T5 layer norm as the A100 pipeline.
    sys.modules["apex"] = None

    from tianyi.models.sd35_chinese_line_art.infer import load_pipeline as load_sd35
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    return load_sd35(config, device="mlu:0")


def generate(pipe, prompt, *, seed, generator_device, **sampling):
    import torch

    from tianyi.platforms.MLU_590.sd_initial_noise import initial_latents

    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.transformer.config.in_channels,
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    with torch.inference_mode():
        generator = torch.Generator(generator_device).manual_seed(seed)
        latents = initial_latents(seed, generator.device, shape, dtype=torch.bfloat16)
        generator.set_offset(4)
        return pipe(
            prompt=prompt, generator=generator, latents=latents, **sampling
        ).images[0]


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/sd35_chinese_line_art"
    run_cli(
        load_pipeline,
        config / "config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
