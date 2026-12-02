"""Generate a semi-realistic illustration with EimisSemiRealistic v1.0."""

from pathlib import Path

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_single_file(config)
    sd15 = config["original_config"]
    pipe.scheduler = PNDMScheduler.from_pretrained(
        sd15["repo_id"], revision=sd15["revision"], subfolder="scheduler"
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
