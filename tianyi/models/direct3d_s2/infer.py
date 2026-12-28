"""Reconstruct a mesh from an image using Direct3D-S2 v1.1."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download


def reconstruct(images, output, seed=42, device="cuda:0"):
    from direct3d_s2.pipeline import Direct3DS2Pipeline

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    snapshot = Path(snapshot_download(**config["checkpoint"]))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    getattr(torch, torch.device(device).type).manual_seed_all(seed)
    torch.set_num_threads(4)
    pipeline = Direct3DS2Pipeline.from_pretrained(str(snapshot / config["subfolder"]))
    pipeline.to(device)
    with torch.inference_mode():
        mesh = pipeline(
            str(images["front"]),
            generator=torch.Generator(device=device).manual_seed(seed),
            **config["sampling"],
        )["mesh"]
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output)


def main(reconstructor=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    reconstructor({"front": args.image}, args.output, args.seed)


if __name__ == "__main__":
    main()
