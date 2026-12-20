"""Run FLUX Seamless Texture on MLU590."""

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux import configure
from tianyi.platforms.MLU_590.flux_lora import MODELS


def load_model(config):
    return configure(load_pipeline(config, device="mlu:0"))


if __name__ == "__main__":
    run_cli(load_model, MODELS / "flux_seamless_texture/config.json", __doc__)
