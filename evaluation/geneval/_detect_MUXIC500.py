"""Run GenEval detection and CLIP scoring on the MetaX C500 host."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.hub import download_url_to_file, get_dir, set_dir

from ._detect import detect

CLIP_SHA256 = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA256}/ViT-L-14.pt"


def clip_weights():
    cache = Path(get_dir()) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    converted = cache / "ViT-L-14-openclip-state-dict.pt"
    if not converted.is_file():
        checkpoint = cache / "ViT-L-14.pt"
        if not checkpoint.is_file():
            download_url_to_file(CLIP_URL, str(checkpoint), hash_prefix=CLIP_SHA256)
        state = torch.jit.load(str(checkpoint), map_location="cpu").eval().state_dict()
        for key in ("input_resolution", "context_length", "vocab_size"):
            state.pop(key, None)
        with TemporaryDirectory(dir=cache) as directory:
            output = Path(directory) / converted.name
            torch.save(state, output)
            output.replace(converted)
    return converted


if __name__ == "__main__":
    set_dir(str(Path(os.environ["HF_HOME"]) / "torch" / "hub"))
    images, results, *options = sys.argv[1:]
    if "--clip-pretrained" not in options:
        options = ["--clip-pretrained", clip_weights(), *options]
    detect(images, results, options=options)
