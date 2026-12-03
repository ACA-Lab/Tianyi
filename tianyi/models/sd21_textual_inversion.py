"""Load a learned token into the published Stable Diffusion 2.1 base."""

import json
from functools import partial
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files


def load_pipeline(config):
    base = json.loads(
        Path(__file__).with_name("sd21_textual_inversion_base.json").read_text()
    )
    weight_format = config.get("base_weight_format", "bin")
    snapshot = download_files(
        base["repo_id"],
        base["revision"],
        base["files"] | base["weights"][weight_format],
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=torch.float16,
        safety_checker=None,
        use_safetensors=weight_format == "safetensors",
    ).to("cuda:0")
    # Diffusers immediately replaces the new token rows with the trained vectors.
    encoder = pipe.text_encoder
    encoder.resize_token_embeddings = partial(
        encoder.resize_token_embeddings, mean_resizing=False
    )
    embedding = hf_hub_download(**config["embedding"])
    pipe.load_textual_inversion(embedding, token=config["token"])
    return pipe
