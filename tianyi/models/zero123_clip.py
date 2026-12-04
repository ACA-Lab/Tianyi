"""Fetch the original CLIP ViT-L/14 checkpoint used by Zero123."""

from pathlib import Path

import pooch
import torch

CLIP_HASH = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_HASH}/ViT-L-14.pt"


def download_clip():
    return pooch.retrieve(
        CLIP_URL,
        known_hash="sha256:" + CLIP_HASH,
        path=Path(torch.hub.get_dir()) / "checkpoints",
        fname="ViT-L-14.pt",
    )
