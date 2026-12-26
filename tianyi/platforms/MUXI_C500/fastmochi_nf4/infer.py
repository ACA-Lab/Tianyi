"""Generate FastMochi videos with the NF4 transformer on MetaX C500."""

from pathlib import Path

import torch
from diffusers import MochiPipeline, MochiTransformer3DModel
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HOME

from tianyi.models.fastmochi_nf4 import infer
from tianyi.models.video_diffusion import run_cli

CONFIG = Path(infer.__file__).with_name("config.json")


def transformer_path(checkpoint):
    return Path(HF_HOME) / "fastmochi_nf4" / checkpoint["revision"]


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    transformer = MochiTransformer3DModel.from_pretrained(
        transformer_path(checkpoint), torch_dtype=torch.bfloat16
    )
    pipe = MochiPipeline.from_pretrained(
        snapshot_download(**checkpoint),
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG)
