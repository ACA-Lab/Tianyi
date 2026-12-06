"""Run MIT HAN Lab's packed INT4 FLUX.1 Fill on MLU590."""

import json
import sys
from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.image_to_image import run_cli

MODELS = Path(__file__).resolve().parents[3] / "models"


def load_pipeline(config):
    import torch
    from diffusers import FluxFillPipeline
    from huggingface_hub import snapshot_download

    from tianyi.models.modelscope_files import download_files
    from tianyi.platforms.MLU_590.precision import set_precision

    from .mlu_flux_blocks import load_transformer

    set_precision()
    runtime = json.loads(Path(__file__).with_name("config.json").read_text())
    base = download_files(**runtime["base"])
    packed = snapshot_download(
        **config["transformer"],
        allow_patterns=[
            "config.json",
            "transformer_blocks.safetensors",
            "unquantized_layers.safetensors",
        ],
    )
    return FluxFillPipeline.from_pretrained(
        base,
        transformer=load_transformer(packed),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to("mlu:0")


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.full_frame_inpainting import edit_full_frame

    run_cli(
        load_pipeline,
        partial(edit_full_frame, generator_device="mlu:0"),
        MODELS / "mit_svdq_int4_flux_fill" / "config.json",
        __doc__,
    )


if __name__ == "__main__":
    main()
