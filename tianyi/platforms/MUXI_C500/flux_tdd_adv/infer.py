"""Generate images with the FLUX TDD ADV LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.diffusion_lora import load_fused_adapter
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_fused_adapter, Path(__file__).with_name("config.json"), __doc__)
