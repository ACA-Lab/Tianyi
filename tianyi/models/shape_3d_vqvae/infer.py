"""Reconstruct the surface occupancy of an OBJ mesh with 3DVQVAE."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from huggingface_hub import hf_hub_download
from trellis.models.sparse_structure_vqvae import VQVAE3D


def voxelize(path, resolution):
    mesh = trimesh.load(path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    lower, upper = vertices.min(), vertices.max()
    if upper <= lower:
        raise ValueError(f"Mesh has no spatial extent: {path}")
    mesh.vertices = np.clip(
        (vertices - lower) / (upper - lower) - 0.5, -0.5 + 1e-6, 0.5 - 1e-6
    )
    centers = mesh.voxelized(pitch=1 / resolution, method="subdivide").points
    rotation = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    centers = centers @ rotation[:3, :3].T
    indices = np.floor((centers + 0.5) * resolution).astype(np.int64)
    indices = np.clip(indices, 0, resolution - 1)
    occupancy = np.zeros((resolution,) * 3, dtype=bool)
    occupancy[tuple(indices.T)] = True
    return occupancy


def load_model(config, device="cuda"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    network = VQVAE3D(num_embeddings=config["num_embeddings"])
    network.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    return network.to(device).eval()


def reconstruct(network, mesh, resolution, output, device="cuda"):
    occupancy = voxelize(mesh, resolution)
    inputs = torch.as_tensor(occupancy, dtype=torch.float32, device=device)[None, None]
    with torch.inference_mode():
        indices = network.Encode(inputs)
        result = network.Decode(indices)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        original=occupancy,
        reconstructed=result[0, 0].cpu().numpy() > 0,
        token_indices=indices.cpu().numpy(),
    )


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mesh", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mesh and args.output is None:
        parser.error("--mesh requires --output")
    if args.requests:
        rows = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        rows = [{"mesh": args.mesh, "output": args.output}]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(4)
    torch.manual_seed(42)
    network = load_model(config, device)
    for row in rows:
        reconstruct(
            network,
            Path(row["mesh"]),
            config["resolution"],
            Path(row["output"]),
            device,
        )


if __name__ == "__main__":
    main()
