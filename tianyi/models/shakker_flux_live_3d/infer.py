"""Generate images with the Shakker FLUX Live 3D LoRA."""

from pathlib import Path

from tianyi.models.flux_lora_fused import load_pipeline
from tianyi.models.text_to_image import run_cli


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
