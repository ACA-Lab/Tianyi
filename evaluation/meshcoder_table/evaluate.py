"""Prepare the frozen office-table fixture and score reconstructed geometry."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ASSET = (
    "https://raw.githubusercontent.com/MarcusLoppe/meshgpt-pytorch/"
    "8985669c284bd01740e6890b654a288a37896856/demo_mesh/office%20table.glb"
)
ASSET_SHA = "3bffc76f40a4f4127929af436362eb3ec53864651a988ded7ae60d23ba5d1a13"
POINT_SEED = 91020260930
POINT_SAMPLES = 16_384
SCORE_SEED = 42
SCORE_SAMPLES = 20_000


def load_table(directory):
    asset = directory / "office_table.glb"
    if not asset.is_file():
        with urlopen(ASSET, timeout=60) as response:
            asset.write_bytes(response.read())
    if sha256(asset.read_bytes()).hexdigest() != ASSET_SHA:
        raise ValueError("The MeshGPT table source differs from the archived fixture")
    source = trimesh.load(asset, force="scene", process=False)
    original = trimesh.util.concatenate(tuple(source.dump()))
    vertices = np.asarray(original.vertices, dtype=np.float32)
    faces = np.asarray(original.faces, dtype=np.int64)
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    vertices = (vertices - (lower + upper) / 2) / max((upper - lower) / 2)
    return vertices, faces


def prepare(directory):
    import torch
    from pytorch3d.ops import sample_points_from_meshes
    from pytorch3d.structures import Meshes

    vertices, faces = load_table(directory)
    torch.manual_seed(POINT_SEED)
    points, normals = sample_points_from_meshes(
        Meshes([torch.from_numpy(vertices)], [torch.from_numpy(faces)]),
        POINT_SAMPLES,
        return_normals=True,
    )
    np.savez(directory / "points.npz", points=points.numpy(), normals=normals.numpy())
    trimesh.Trimesh(vertices, faces, process=False).export(directory / "reference.ply")


def normalized_samples(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    points, _ = trimesh.sample.sample_surface(mesh, SCORE_SAMPLES, seed=SCORE_SEED)
    lower, upper = points.min(axis=0), points.max(axis=0)
    size = np.linalg.norm(upper - lower)
    if size == 0:
        raise ValueError(f"No measurable surface in {path}")
    return (points - (lower + upper) / 2) / size


def score(prediction, reference):
    predicted = normalized_samples(prediction)
    target = normalized_samples(reference)
    transform, aligned, cost = trimesh.registration.icp(
        predicted,
        target,
        max_iterations=20,
        scale=False,
        reflection=False,
        translation=True,
    )
    forward = cKDTree(target).query(aligned)[0].mean()
    backward = cKDTree(aligned).query(target)[0].mean()
    return {
        "chamfer_l1": float((forward + backward) / 2),
        "prediction_to_reference": float(forward),
        "reference_to_prediction": float(backward),
        "icp_transform": transform.tolist(),
        "icp_cost": float(cost),
    }


def main(prepare_fixture=prepare):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, help="Score the generated mesh")
    args = parser.parse_args()
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    if args.prediction is None:
        prepare_fixture(directory)
    else:
        result = json.dumps(
            score(args.prediction, directory / "reference.ply"), indent=2
        )
        (directory / "metrics.json").write_text(result + "\n")
        print(result)


if __name__ == "__main__":
    main()
