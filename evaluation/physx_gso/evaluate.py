"""Score PhysX mesh geometry on the held-out GSO FIRE_ENGINE fixture."""

import argparse
import itertools
import json
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluation.gso_geometry._dataset import prepare
from evaluation.gso_registered_data import rendering_archive
from evaluation.gso_tableware.score import normalize

FIXTURES = Path(__file__).parents[1] / "gso_geometry" / "fixtures.json"
POSITION = 2


def score(mesh, ground_truth):
    surface = trimesh.load(mesh, force="mesh", process=False)
    points, _ = trimesh.sample.sample_surface(surface, 20000, seed=42)
    predicted, _ = normalize(points)
    reference, _ = normalize(np.load(ground_truth))
    rng = np.random.default_rng(42)
    subset_pred = predicted[rng.choice(len(predicted), 3000, replace=False)]
    subset_ref = reference[rng.choice(len(reference), 3000, replace=False)]
    best = None
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, order] @ np.diag(signs)
            if np.linalg.det(rotation) < 0:
                continue
            transform, _, cost = trimesh.registration.icp(
                subset_pred @ rotation,
                subset_ref,
                max_iterations=10,
                scale=False,
                reflection=False,
                translation=True,
            )
            if best is None or cost < best[0]:
                best = cost, rotation, transform
    coarse, rotation, transform = best
    initial = trimesh.transform_points(predicted @ rotation, transform)
    _, aligned, fine = trimesh.registration.icp(
        initial,
        reference,
        max_iterations=20,
        scale=False,
        reflection=False,
        translation=True,
    )
    forward = cKDTree(reference).query(aligned)[0].mean()
    backward = cKDTree(aligned).query(reference)[0].mean()
    return {
        "value": float((forward + backward) / 2),
        "pred_to_gt": float(forward),
        "gt_to_pred": float(backward),
        "coarse_icp_cost": float(coarse),
        "final_icp_cost": float(fine),
    }


def main(package="tianyi.models", models=("physx_anything", "physx_omni")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/physx_gso"))
    parser.add_argument("--model", choices=models, default=models[0])
    args = parser.parse_args()
    output = args.output_dir
    (output / "inputs").mkdir(parents=True, exist_ok=True)
    (output / "references").mkdir(exist_ok=True)
    fixture = json.loads(FIXTURES.read_text())[POSITION]
    with ZipFile(rendering_archive()) as archive:
        prepare(archive, fixture, POSITION, output)
    name = fixture["object_id"]
    inference = import_module(f"{package}.{args.model}.infer")
    mesh = inference.generate(output / "inputs" / f"{name}.png", output / "mesh.ply")
    result = {
        "model": args.model,
        "metric": "GSO 24-orientation ICP symmetric Chamfer-L1",
        "object": fixture["key"],
        **score(mesh, output / "references" / f"{name}.npy"),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
