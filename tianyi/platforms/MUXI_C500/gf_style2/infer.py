"""Generate images with Gf_style2 and DPM++ SDE Karras."""

from functools import partial
from pathlib import Path

from diffusers import DPMSolverSDEScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, *, seed, **sampling):
    pipe.scheduler = DPMSolverSDEScheduler.from_config(
        pipe.scheduler.config, noise_sampler_seed=seed
    )
    return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        partial(load_sd15_single_file, scheduler_class=DPMSolverSDEScheduler),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
