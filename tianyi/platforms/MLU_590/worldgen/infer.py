"""Generate WorldGen text-to-scene previews on MLU590."""

from pathlib import Path

from peft.tuners.lora import model as peft_lora

from tianyi.models.diffusion_lora import load_pipeline as load_lora
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    set_precision()
    peft_lora.is_bnb_available = lambda: False
    peft_lora.is_bnb_4bit_available = lambda: False
    return load_lora(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
