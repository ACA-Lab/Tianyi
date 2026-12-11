"""Generate an image with the FLUX SRPO Rank-128 R&Q LoRA."""

from functools import partial
from pathlib import Path

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.flux_srpo_rank128_rq.convert import convert_lora
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, convert_lora=convert_lora),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
