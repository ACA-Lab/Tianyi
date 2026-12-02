"""Generate images with Runway Stable Diffusion v1.5."""

from pathlib import Path

from diffusers import PNDMScheduler
from transformers import CLIPImageProcessor

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_single_file(config, scheduler_class=PNDMScheduler)
    pipe.register_modules(feature_extractor=CLIPImageProcessor())
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
