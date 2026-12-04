"""Reconstruct a textured mesh and point cloud with Stable Point Aware 3D."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from spar3d.system import SPAR3D


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    image_encoder = snapshot_download(**config["image_encoder"])
    model = SPAR3D.from_pretrained(
        checkpoint,
        config_name="config.yaml",
        weight_name="model.safetensors",
        low_vram_mode=True,
        image_encoder=image_encoder,
    )
    return model.to("cuda").eval()


def export_mesh(model, image_path, output, points=None):
    with Image.open(image_path) as source:
        image = source.convert("RGBA")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        mesh, result = model.run_image(
            [image],
            bake_resolution=512,
            remesh="none",
            vertex_count=-1,
            return_points=True,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output, include_normals=True)
    if points is not None:
        points.parent.mkdir(parents=True, exist_ok=True)
        result["point_clouds"][0].export(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--points", type=Path)
    args = parser.parse_args()
    export_mesh(load_model(), args.image, args.output, args.points)


if __name__ == "__main__":
    main()
