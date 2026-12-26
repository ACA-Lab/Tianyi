"""Generate images with Animation2K on MetaX C500."""

from pathlib import Path

from tianyi.models.diffusion_lora import load_pipeline as load_lora
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_lora(config)
    pipe.set_adapters(pipe.get_active_adapters(), adapter_weights=[1.2])
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
