"""Load a learned token into a published Stable Diffusion 2.x base."""

import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.textual_inversion import load_embedding


def load_pipeline(config):
    weight_format = config.get("base_weight_format", "bin")
    if "base" in config:
        snapshot = download_files(**config["base"])
    else:
        base = json.loads(
            Path(__file__).with_name("sd21_textual_inversion_base.json").read_text()
        )
        snapshot = download_files(
            base["repo_id"],
            base["revision"],
            {**base["files"], **base["weights"][weight_format]},
        )
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=torch.float16,
        safety_checker=None,
        use_safetensors=weight_format == "safetensors",
        variant=config.get("variant"),
    ).to("cuda:0")
    load_embedding(pipe, config["embedding"], config["token"])
    return pipe
