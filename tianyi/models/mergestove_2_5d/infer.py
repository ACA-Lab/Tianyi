"""Run MergeStove 2.5D with the author's two-pass sampler."""

from functools import partial
from math import ceil
from pathlib import Path

import torch
from diffusers import DPMSolverSDEScheduler, StableDiffusionImg2ImgPipeline
from diffusers.schedulers.scheduling_dpmsolver_sde import BrownianTreeNoiseSampler
from torch.nn.functional import interpolate

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


class MergeStoveScheduler(DPMSolverSDEScheduler):
    def step(self, model_output, timestep, sample, **kwargs):
        # The SDE sampler draws its own noise, independent of the pipeline generator.
        if self.noise_sampler is None:
            device = sample.device
            noise = BrownianTreeNoiseSampler(
                torch.empty_like(sample, device="cpu"),
                self.sigmas[self.sigmas > 0].min(),
                self.sigmas.max(),
                self.noise_sampler_seed,
            )
            self.noise_sampler = lambda start, end: noise(start, end).to(device)
        return super().step(model_output, timestep, sample, **kwargs)


def load_mergestove(config, *, device):
    pipe = load_pipeline(config, device=device)
    pipe.scheduler = MergeStoveScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    return pipe


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    generator_device,
    hires_scale,
    hires_strength,
    num_inference_steps,
    **sampling,
):
    generator = torch.Generator(generator_device).manual_seed(seed)
    pipe.scheduler.noise_sampler_seed = seed
    latents = pipe(
        prompt=prompt,
        generator=generator,
        num_inference_steps=num_inference_steps,
        output_type="latent",
        **sampling,
    ).images
    # Img2img keeps only the last floor(steps * strength) steps.
    return StableDiffusionImg2ImgPipeline.from_pipe(pipe, torch_dtype=pipe.dtype)(
        prompt=prompt,
        generator=generator,
        image=interpolate(latents, scale_factor=hires_scale, mode="bilinear"),
        negative_prompt=sampling["negative_prompt"],
        guidance_scale=sampling["guidance_scale"],
        strength=hires_strength,
        num_inference_steps=ceil(num_inference_steps / hires_strength),
    ).images[0]


def main(device="cuda:0"):
    run_cli(partial(load_mergestove, device=device), CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()
