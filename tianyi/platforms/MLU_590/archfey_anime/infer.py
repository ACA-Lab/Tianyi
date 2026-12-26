"""Generate anime illustrations with Archfey Anime on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd_philox import generate

CONFIG = Path(__file__).resolve().parents[3] / "models/archfey_anime/config.json"


def load_pipeline(config):
    import peft.tuners.lora.model as lora_model
    import torch_mlu  # noqa: F401

    from tianyi.models.diffusion_lora import load_named_adapter

    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    return load_named_adapter(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
