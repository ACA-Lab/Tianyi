"""Run Diffusion-DPO SD 1.5 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download

from tianyi.models.dpo_sd15_text2image_v1.infer import load_pipeline as load_dpo
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    clip = snapshot_download(
        "openai/clip-vit-large-patch14",
        revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
        allow_patterns=[
            "config.json",
            "merges.txt",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    )
    return load_dpo(config, device="mlu:0", clip_directory=clip)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "dpo_sd15_text2image_v1" / "config.json", __doc__)
