"""Run Proteus v0.4 with the accepted SDXL and KDPM2 draws on C500."""

from pathlib import Path

import torch
from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete

from tianyi.models.proteus_v0_4 import infer
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500._philox import fp16_normal

LATENT_SHAPE = (1, 4, 128, 128)


def draw_noise(shape, generator=None, device=None, dtype=None, layout=None):
    if tuple(shape) != LATENT_SHAPE or dtype != torch.float16:
        raise RuntimeError("Proteus v0.4 expects one 1024 × 1024 FP16 sample.")
    offset = generator.get_offset()
    noise = fp16_normal(generator.initial_seed(), offset, LATENT_SHAPE)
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
