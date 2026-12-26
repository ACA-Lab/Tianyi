"""Reconstruct a mesh from an RGBA image with Direct3D-S2 v1.1."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/direct3d_s2/config.json"


def reconstruct(images, output, seed=42):
    prepare_runtime()
    from direct3d_s2.pipeline import Direct3DS2Pipeline

    with Image.open(images["front"]) as image:
        if "A" not in image.getbands():
            raise ValueError("Use an RGBA image with the background removed")
    config = json.loads(CONFIG.read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"])) / config["subfolder"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    torch.set_num_threads(4)
    pipeline = Direct3DS2Pipeline.from_pretrained(str(checkpoint))
    pipeline.to("mlu")
    with torch.inference_mode():
        mesh = pipeline(
            str(images["front"]),
            generator=torch.Generator(device="mlu").manual_seed(seed),
            **config["sampling"],
        )["mesh"]
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    reconstruct({"front": args.image}, args.output, args.seed)


if __name__ == "__main__":
    main()
