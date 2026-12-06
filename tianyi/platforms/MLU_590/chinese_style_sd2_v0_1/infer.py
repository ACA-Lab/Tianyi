"""Generate images with Midu Chinese Style Stable Diffusion 2 v0.1 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers.models.attention_processor import AttnProcessor

from tianyi.models.chinese_style_sd2_v0_1.infer import load_pipeline as load_midu
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_midu(config, device="mlu:0")
    pipe.unet.set_attn_processor(AttnProcessor())
    pipe.vae.set_attn_processor(AttnProcessor())
    pipe.text_encoder.set_attn_implementation("eager")
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "chinese_style_sd2_v0_1/config.json", __doc__)
