"""Extract the 384-dimensional CLS features of DINOv3 ViT-S/16+."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.dino_features import cls_tokens, load
from tianyi.models.image_features import run_cli


def load_encoder(device="cuda:0"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return load(snapshot_download(**config), device)


def encode_files(paths, encoder_factory=load_encoder):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return cls_tokens(*encoder_factory(), images).cpu().numpy()


if __name__ == "__main__":
    run_cli(encode_files, __doc__)
