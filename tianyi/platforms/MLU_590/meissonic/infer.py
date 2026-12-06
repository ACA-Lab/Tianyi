"""Generate images with Meissonic's discrete-token pipeline on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import VQModel
from huggingface_hub import snapshot_download
from src.pipeline import Pipeline
from src.scheduler import Scheduler
from src.transformer import Transformer2DModel
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    clip = snapshot_download(
        **config["openclip"], allow_patterns=["config.json", "model.safetensors"]
    )
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    return Pipeline(
        vqvae=VQModel.from_pretrained(snapshot, subfolder="vqvae", **options),
        tokenizer=CLIPTokenizer.from_pretrained(
            snapshot, subfolder="tokenizer", local_files_only=True
        ),
        text_encoder=CLIPTextModelWithProjection.from_pretrained(clip, **options),
        transformer=Transformer2DModel.from_pretrained(
            snapshot, subfolder="transformer", **options
        ),
        scheduler=Scheduler.from_pretrained(
            snapshot, subfolder="scheduler", local_files_only=True
        ),
    ).to("mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "meissonic/config.json", __doc__)
