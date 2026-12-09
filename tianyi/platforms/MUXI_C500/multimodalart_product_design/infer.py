"""Generate images with the FLUX Product Design adapter on MetaX C500."""

from pathlib import Path

from peft.tuners.lora import model as lora_model

from tianyi.models.multimodalart_product_design import infer
from tianyi.models.text_to_image import run_cli


def bitsandbytes_available():
    return False


if __name__ == "__main__":
    lora_model.is_bnb_available = bitsandbytes_available
    lora_model.is_bnb_4bit_available = bitsandbytes_available
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
