"""Generate an image with the DALL-E 3 XL LoRA on Juggernaut XL v5."""

from pathlib import Path

from tianyi.models.stable_diffusion_xl import load_lora_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_lora_pipeline, Path(__file__).with_name("config.json"), __doc__)
