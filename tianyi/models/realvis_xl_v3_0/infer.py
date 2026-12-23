"""Generate images with RealVisXL v3.0 and DPM++ SDE Karras."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverSDEScheduler
from diffusers.schedulers.scheduling_dpmsolver_sde import BrownianTreeNoiseSampler

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


class RealVisScheduler(DPMSolverSDEScheduler):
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


def load_realvis(config, *, device):
    model = dict(config)
    scheduler = model.pop("scheduler")
    pipe = load_pipeline(model, device=device)
    pipe.scheduler = RealVisScheduler.from_config(pipe.scheduler.config, **scheduler)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    pipe.scheduler.noise_sampler_seed = seed
    return generate_image(pipe, prompt, seed=seed, **sampling)


def main(device="cuda:0"):
    run_cli(
        partial(load_realvis, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
