"""Run Hyper-SD 8-step CFG LoRA (SDXL) on one CUDA device."""

from pathlib import Path

from tianyi.models.sdxl_lora import load_pipeline
from tianyi.models.text_to_image import run_cli


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
