"""Extract a normalized DINOv3 ViT-L/16 CLS embedding."""

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import normalize

from tianyi.models.dino_features import cls_tokens, load


def checkpoint():
    return snapshot_download(
        **json.loads(Path(__file__).with_name("config.json").read_text())
    )


def encode(processor, model, images):
    return normalize(cls_tokens(processor, model, images), dim=1).cpu().numpy()


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    processor, model = load(checkpoint(), device)
    with Image.open(args.image) as image:
        feature = encode(processor, model, [image.convert("RGB")])[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, feature)


if __name__ == "__main__":
    main()
