"""Generate images with A Certain Thing on MetaX C500."""

from pathlib import Path

from diffusers import EulerAncestralDiscreteScheduler
from diffusers.models.attention_processor import AttnProcessor

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_sd(config)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.unet.set_attn_processor(AttnProcessor())
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
