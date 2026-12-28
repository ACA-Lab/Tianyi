"""Compare native TRELLIS.2 vertices to the GSO tableware reference surface."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluation.gso_tableware.score import normalize, sampled_surface


def score(vertices, reference, transform):
    predicted, _ = normalize(vertices.astype(np.float64))
    target, _ = normalize(sampled_surface(reference))
    target = target @ transform[:3, :3].T + transform[:3, 3]
    matrix, registered, cost = trimesh.registration.icp(
        predicted,
        target,
        max_iterations=20,
        scale=False,
        reflection=False,
        translation=True,
    )
    forward = float(cKDTree(target).query(registered)[0].mean())
    backward = float(cKDTree(registered).query(target)[0].mean())
    return {
        "chamfer": (forward + backward) / 2,
        "vertices": len(vertices),
        "reference_points": len(target),
        "icp_cost": float(cost),
        "icp_transform": matrix.tolist(),
    }


def main(device=None):
    from evaluation.gso_tableware.data import prepare
    from tianyi.models.trellis2_4b.infer import generate, load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["trellis2_4b"])
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    image, reference, transform = prepare(output / "inputs")
    geometry = output / "geometry.npz"
    generate(load_model(device), image, geometry)
    with np.load(geometry) as data:
        metrics = score(data["vertices"], reference, np.asarray(transform))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
