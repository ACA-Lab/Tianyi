"""Run RealVisXL v3.0 with DPM++ SDE Karras on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import DPMSolverSDEScheduler
from diffusers.schedulers.scheduling_dpmsolver_sde import BrownianTreeNoiseSampler

from tianyi.models.realvis_xl_v3_0 import infer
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


def load_realvis(config):
    model = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    del model["scheduler"]
    pipe = load_pipeline(model)
    pipe.scheduler = RealVisScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    pipe.scheduler.noise_sampler_seed = seed
    return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_realvis,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
