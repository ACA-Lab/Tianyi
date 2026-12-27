"""Edit a source image with the Nunchaku INT4 Kontext checkpoint on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import FluxKontextPipeline
from diffusers.pipelines.flux import pipeline_flux_kontext
from huggingface_hub import hf_hub_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.nunchaku_flux_kontext.infer import download_base, edit
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.nunchaku_031_flux1_dev.transformer import (
    load_transformer,
)

from . import ops


def load_pipeline(config):
    torch.set_num_threads(4)
    transformer = load_transformer(
        hf_hub_download(**config["transformer"]),
        device="npu:0",
        torch_dtype=torch.bfloat16,
        block_ops=ops,
    )
    return FluxKontextPipeline.from_pretrained(
        download_base(),
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to("npu:0")


if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3] / "models/nunchaku_flux_kontext/config.json"
    )
    noise = partial(draw_noise, fused_angle=True)
    with patch.object(pipeline_flux_kontext, "randn_tensor", noise):
        run_cli(load_pipeline, partial(edit, generator_device="npu:0"), config, __doc__)
