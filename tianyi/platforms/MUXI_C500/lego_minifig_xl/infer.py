"""Generate images with the LEGO Minifig XL LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models import diffusion_lora
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = diffusion_lora.load_pipeline(config)
    pipe.set_adapters(
        pipe.get_active_adapters(), adapter_weights=[config["lora_scale"]]
    )
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
