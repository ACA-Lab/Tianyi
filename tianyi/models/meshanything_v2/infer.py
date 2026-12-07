"""Simplify a mesh with MeshAnything V2."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from huggingface_hub import hf_hub_download
from MeshAnything.models.meshanything_v2 import MeshAnythingV2
from safetensors.torch import load_model

REPO_ID = "Yiwen-ntu/MeshAnythingV2"
REVISION = "eaa7704d9d0c58456ab415e880e3fb82db9b3c81"


def load_pipeline(device="cuda"):
    config = hf_hub_download(REPO_ID, "config.json", revision=REVISION)
    checkpoint = hf_hub_download(REPO_ID, "model.safetensors", revision=REVISION)
    model = MeshAnythingV2(opt_config=config)
    load_model(model, checkpoint, strict=True)
    return model.to(device).eval()


def load_points(path, device="cuda"):
    mesh = trimesh.load(path)
    coordinates, faces = mesh.sample(8192, return_index=True)
    normals = mesh.face_normals[faces]
    center = (coordinates.min(axis=0) + coordinates.max(axis=0)) / 2
    radius = np.abs(coordinates - center).max()
    # The benchmark records the transform before the model's FP16 quantization.
    quantized = coordinates.astype(np.float16)
    midpoint = (quantized.min(axis=0) + quantized.max(axis=0)) / 2
    centered = quantized - midpoint
    normalized = centered / np.abs(centered).max() * 0.9995
    points = np.concatenate([normalized, normals], axis=-1, dtype=np.float16)
    return torch.from_numpy(points).unsqueeze(0).to(device), {
        "center": center.tolist(),
        "radius": float(radius),
    }


@torch.inference_mode()
def generate(model, points):
    with torch.autocast(points.device.type, dtype=torch.float16):
        triangles = model(points, sampling=False)[0].reshape(-1, 9)
    vertices = triangles[torch.isfinite(triangles).all(dim=1)]
    vertices = vertices.reshape(-1, 3).float().cpu().numpy()
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False
    )
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    return mesh


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = load_pipeline(device)
    points, normalization = load_points(args.input, device)
    mesh = generate(model, points)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)
    args.output.with_suffix(".normalization.json").write_text(
        json.dumps(normalization, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
