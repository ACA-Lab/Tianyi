"""Extract a normalized DINOv3 ViT-L/16 CLS embedding."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoModel


def checkpoint():
    return snapshot_download(
        **json.loads(Path(__file__).with_name("config.json").read_text())
    )


def load(directory, device):
    return AutoImageProcessor.from_pretrained(directory), AutoModel.from_pretrained(
        directory, torch_dtype=torch.float32
    ).to(device).eval()


@torch.inference_mode()
def encode(processor, model, images):
    inputs = processor(images=images, return_tensors="pt").to(model.device)
    features = model(**inputs).last_hidden_state[:, 0, :].float()
    return normalize(features, dim=1).cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    processor, model = load(checkpoint(), "cuda:0")
    with Image.open(args.image) as image:
        feature = encode(processor, model, [image.convert("RGB")])[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, feature)
