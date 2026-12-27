"""Fill a full-frame mask with Nunchaku's INT4 FLUX.1 transformer."""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import FluxFillPipeline
from diffusers.models.autoencoders import vae
from diffusers.pipelines.flux import pipeline_flux_fill
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux_controlnet import draw
from tianyi.platforms.Ascend_910B.nunchaku_031_flux1_dev import ops
from tianyi.platforms.Ascend_910B.nunchaku_031_flux1_dev.transformer import (
    load_transformer,
)


def load_pipeline(config, *, block_ops=ops):
    torch.set_num_threads(4)
    weights = config["transformer"]
    if "filename" in weights:
        checkpoint = hf_hub_download(**weights)
    else:
        checkpoint = snapshot_download(
            **weights,
            allow_patterns=[
                "config.json",
                "transformer_blocks.safetensors",
                "unquantized_layers.safetensors",
            ],
        )
    transformer = load_transformer(
        checkpoint, device="npu:0", torch_dtype=torch.bfloat16, block_ops=block_ops
    )
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder*/*",
            "tokenizer*/*",
            "vae/*",
        ],
    )
    return FluxFillPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("npu:0")


def edit(pipe, request, sampling):
    # The source, initial noise and masked image share one Philox sequence.
    offsets = count()

    def sample(shape, **kwargs):
        return draw(shape, counter=next(offsets), **kwargs)

    with (
        patch.object(vae, "randn_tensor", sample),
        patch.object(pipeline_flux_fill, "randn_tensor", sample),
    ):
        edit_full_frame(pipe, request, sampling, generator_device="npu:0")


if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/nunchaku_flux_fill/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
