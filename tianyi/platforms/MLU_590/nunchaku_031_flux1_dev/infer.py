"""Generate images with Nunchaku 0.3.1 FLUX.1-dev on MLU590."""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/nunchaku_031_flux1_dev/config.json"
)


def load_pipeline(config):
    from diffusers import AutoencoderKL, FluxPipeline
    from transformers import CLIPTextModel, T5EncoderModel

    from tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.mlu_flux_blocks import (
        load_transformer,
    )

    from .transformer import Nunchaku031Transformer, residual_fma

    torch.set_num_threads(8)
    set_precision()
    source = snapshot_download(**config["quantized_transformer"])
    transformer = load_transformer(
        source, transformer_class=Nunchaku031Transformer, residual_fma=residual_fma
    )
    base = download_files(**config["base"])
    components = {
        name: component.from_pretrained(
            base / name,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).to("mlu")
        for name, component in (
            ("text_encoder", CLIPTextModel),
            ("text_encoder_2", T5EncoderModel),
            ("vae", AutoencoderKL),
        )
    }
    return FluxPipeline.from_pretrained(
        base,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        **components,
    ).to("mlu")


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
