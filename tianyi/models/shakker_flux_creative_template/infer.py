"""Generate images with the Shakker FLUX One-Click Creative Template LoRA."""

from pathlib import Path

from tianyi.models.flux_lora_fused import load_pipeline
from tianyi.models.flux_lora_offload import generate
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
