"""Estimate depth, world points and cameras with Déjà View Looping Transformer."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from dvlt.model.dvlt.model import DVLT
from dvlt.util.preprocess import preprocess_images
from huggingface_hub import snapshot_download
from PIL import Image


def load_model():
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    path = snapshot_download(
        **checkpoint, allow_patterns=["config.json", "model.safetensors"]
    )
    accelerator = Accelerator(mixed_precision="bf16")
    model = DVLT(img_size=504)
    model.load_pretrained(path, strict=True)
    model.setup_test(accelerator)
    return model, accelerator


@torch.no_grad()
def infer_scene(model_context, paths):
    model, accelerator = model_context
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    batch = preprocess_images(
        images, img_size=504, patch_size=14, device=accelerator.device
    )
    with accelerator.autocast():
        output = model.predict(batch, accelerator)
    cameras = output["cameras"][0]
    return {
        "depths": output["depths"][0].cpu().float().numpy(),
        "world_points": output["world_points"][0].cpu().float().numpy(),
        "extrinsics_c2w": cameras.camera_to_worlds.cpu().float().numpy(),
        "intrinsics": cameras.get_intrinsics_matrices().cpu().float().numpy(),
    }


def depth_maps(arrays):
    return [np.squeeze(view) for view in arrays["depths"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    arrays = infer_scene(load_model(), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()
