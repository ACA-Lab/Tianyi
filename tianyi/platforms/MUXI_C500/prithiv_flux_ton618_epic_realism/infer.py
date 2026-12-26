"""Generate images with the Ton618 Epic Realism LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.prithiv_flux_ton618_epic_realism import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
