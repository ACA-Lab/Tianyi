"""Use a separate FP32 noise stream for each image in the Pokémon DDPM batch."""

import numpy as np
import torch
from diffusers import DDPMPipeline
from diffusers.pipelines.ddpm import pipeline_ddpm
from diffusers.schedulers import scheduling_ddpm

from tianyi.models.unconditional_ddpm import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


class PokemonPipeline(DDPMPipeline):
    @torch.inference_mode()
    def __call__(self, *, generator, num_inference_steps, **kwargs):
        initial = pipeline_ddpm.randn_tensor
        variance = scheduling_ddpm.randn_tensor
        seeds = [g.initial_seed() for g in generator]
        counter = 0

        def draw(shape, **options):
            nonlocal counter
            randn = initial if counter == 0 else variance
            native = randn(shape, **options)
            if native.shape != (len(seeds), 3, 32, 32) or native.dtype != torch.float32:
                raise ValueError("Expected one 32 × 32 FP32 RGB tensor per seed")
            noise = np.stack([normal_noise(seed, counter, 3072) for seed in seeds])
            counter += 1
            return torch.from_numpy(noise).reshape_as(native).to(native.device)

        pipeline_ddpm.randn_tensor = scheduling_ddpm.randn_tensor = draw
        try:
            images = super().__call__(
                generator=generator, num_inference_steps=num_inference_steps, **kwargs
            )
        finally:
            pipeline_ddpm.randn_tensor = initial
            scheduling_ddpm.randn_tensor = variance
        if counter != num_inference_steps:
            raise RuntimeError(
                f"Expected {num_inference_steps} noise draws, got {counter}"
            )
        return images


def run(config):
    set_precision()
    run_cli(config, device="mlu:0", pipeline_class=PokemonPipeline)
