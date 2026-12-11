"""Generate images with the FLUX SRPO Rank-128 R&Q LoRA on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.flux_srpo_rank128_rq.convert import convert_lora
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_fp16 import load_pipeline

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/flux_srpo_rank128_rq/config.json"
    )
    run_cli(
        partial(load_pipeline, cpu_offload=False, convert_lora=convert_lora),
        config,
        __doc__,
    )
