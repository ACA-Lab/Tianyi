"""Generate an image with the SVDQuant INT4 FLUX.1-dev transformer on MLU590."""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/svdq_int4_flux1_dev/config.json"


def load_pipeline(config):
    from diffusers import FluxPipeline

    from tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.mlu_flux_blocks import (
        load_transformer,
    )

    set_precision()
    source = snapshot_download(**config["quantized_transformer"])
    base = download_files(**config["base"])
    return FluxPipeline.from_pretrained(
        base,
        transformer=load_transformer(source),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to("mlu:0")


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    run_cli(load_pipeline, CONFIG, __doc__)
