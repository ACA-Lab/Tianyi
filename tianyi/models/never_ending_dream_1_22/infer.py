"""Generate images with NeverEnding Dream 1.22 and DPM++ SDE Karras."""

from pathlib import Path

import torch
from diffusers import DPMSolverSDEScheduler
from diffusers.schedulers.scheduling_dpmsolver_sde import BrownianTreeNoiseSampler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import generate_image, run_cli

CONFIG = Path(__file__).with_name("config.json")


class KarrasScheduler(DPMSolverSDEScheduler):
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


def generate(pipe, prompt, *, seed, **sampling):
    pipe.scheduler.noise_sampler_seed = seed
    return generate_image(pipe, prompt, seed=seed, **sampling)


def load_pipeline(config, *, device="cuda:0"):
    return load_sd15_single_file(
        config, device=device, scheduler_class=KarrasScheduler, upcast_vae=False
    )


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
