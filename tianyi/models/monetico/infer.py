"""Generate images with Monetico's discrete-token transformer."""

from pathlib import Path

import torch
from diffusers import VQModel
from huggingface_hub import snapshot_download
from tianyi_meissonic.pipeline import Pipeline
from tianyi_meissonic.scheduler import Scheduler
from tianyi_meissonic.transformer import Transformer2DModel
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    return Pipeline(
        vqvae=VQModel.from_pretrained(snapshot, subfolder="vqvae", **options),
        tokenizer=CLIPTokenizer.from_pretrained(
            snapshot, subfolder="tokenizer", local_files_only=True
        ),
        text_encoder=CLIPTextModelWithProjection.from_pretrained(
            snapshot, subfolder="text_encoder", **options
        ),
        transformer=Transformer2DModel.from_pretrained(
            snapshot, subfolder="transformer", **options
        ),
        scheduler=Scheduler.from_pretrained(
            snapshot, subfolder="scheduler", local_files_only=True
        ),
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
