"""Generate images with Yayoi Mix v1 and DPM++ SDE Karras."""

import json
from pathlib import Path

from diffusers import DPMSolverSDEScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.models.yayoi_mix import infer


def load_pipeline(config):
    base = Path(infer.__file__).with_name("config.json")
    config["pipeline_config"] = json.loads(base.read_text())["pipeline_config"]
    return load_embedded_single_file(
        config, scheduler_class=DPMSolverSDEScheduler, upcast_vae=False
    )


def generate(pipe, prompt, *, seed, **sampling):
    pipe.scheduler = DPMSolverSDEScheduler.from_config(
        pipe.scheduler.config, noise_sampler_seed=seed
    )
    return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
