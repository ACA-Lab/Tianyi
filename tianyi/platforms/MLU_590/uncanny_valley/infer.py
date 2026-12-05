"""Run Uncanny Valley on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import DDIMScheduler
from huggingface_hub import snapshot_download

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    clip = snapshot_download(
        "openai/clip-vit-large-patch14",
        revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    )
    return load_single_file(
        config,
        device="mlu:0",
        scheduler_class=DDIMScheduler,
        upcast_vae=True,
        clip_directory=clip,
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "uncanny_valley" / "config.json", __doc__)
