"""Generate images with Vintedois Diffusion v0.2 on MetaX C500."""

from pathlib import Path

from diffusers import EulerAncestralDiscreteScheduler

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.models.vintedois_diffusion_v0_2 import infer


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


def generate(pipe, prompt, **sampling):
    sampling["num_inference_steps"] = 30
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
