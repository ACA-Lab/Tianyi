"""Generate images with the FLUX Ghibsky Illustration LoRA on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fp16 import load_pipeline

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/flux_ghibsky_illustration/config.json"
    )
    run_cli(partial(load_pipeline, cpu_offload=True), config, __doc__)
