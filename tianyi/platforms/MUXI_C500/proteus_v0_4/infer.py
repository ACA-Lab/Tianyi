"""Run Proteus v0.4 with the accepted SDXL and KDPM2 draws on C500."""

from pathlib import Path

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete

from tianyi.models.proteus_v0_4 import infer
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500._philox import philox_words

LATENT_SHAPE = (1, 4, 128, 128)


def latent_noise(seed, offset):
    x, y = philox_words(seed, offset, 4 * 128 * 128)
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * 2**-32)
    radius = np.sqrt(-2 * np.log(x.astype(np.float32) * scale + scale / 2))
    angle = y.astype(np.float32) * turn + turn / 2
    return (radius * np.sin(angle)).astype(np.float16).reshape(LATENT_SHAPE)


def draw_noise(shape, generator=None, device=None, dtype=None, layout=None):
    if tuple(shape) != LATENT_SHAPE or dtype != torch.float16:
        raise RuntimeError("Proteus v0.4 expects one 1024 × 1024 FP16 sample.")
    offset = generator.get_offset()
    noise = latent_noise(generator.initial_seed(), offset)
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise).to(device=device)


def generate(pipe, prompt, **sampling):
    pipeline = pipeline_stable_diffusion_xl
    scheduler = scheduling_k_dpm_2_ancestral_discrete
    original_pipeline_draw = pipeline.randn_tensor
    original_scheduler_draw = scheduler.randn_tensor
    pipeline.randn_tensor = scheduler.randn_tensor = draw_noise
    try:
        return generate_image(pipe, prompt, **sampling)
    finally:
        pipeline.randn_tensor = original_pipeline_draw
        scheduler.randn_tensor = original_scheduler_draw


if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
