"""Reconstruct a colored mesh from one foreground image with TripoSR."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from tsr.system import TSR
from tsr.utils import resize_foreground


def load_model(*, device="cuda:0"):
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**settings["checkpoint"])
    image_encoder = snapshot_download(**settings["image_encoder"])
    model = TSR.from_pretrained(
        checkpoint,
        config_name="config.yaml",
        weight_name="model.ckpt",
        image_encoder=image_encoder,
    )
    model.renderer.set_chunk_size(8192)
    return model.to(device).eval()


def foreground_on_gray(image):
    resized = resize_foreground(image, 0.85)
    rgba = np.asarray(resized).astype(np.float32) / 255.0
    alpha = rgba[:, :, 3:4]
    rgb = rgba[:, :, :3] * alpha + (1 - alpha) * 0.5
    return Image.fromarray((rgb * 255.0).astype(np.uint8))


@torch.inference_mode()
def export_mesh(model, image, output, seed, *, device="cuda:0"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.get_device_module(torch.device(device)).manual_seed_all(seed)
    scene = model([image], device=device)
    mesh = model.extract_mesh(scene, True, resolution=128)[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output))


def main(*, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = (
            foreground_on_gray(source)
            if source.mode == "RGBA"
            else source.convert("RGB")
        )
    export_mesh(load_model(device=device), image, args.output, args.seed, device=device)


if __name__ == "__main__":
    main()
