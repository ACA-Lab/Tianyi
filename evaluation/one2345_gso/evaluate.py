"""Evaluate One-2-3-45 on three registered Google Scanned Objects."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluation.gso_registered_data import prepare_registered_rgb


def sample_surface(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    points, _ = trimesh.sample.sample_surface(mesh, 20000, seed=42)
    return points


def normalize_bbox(points):
    lower, upper = points.min(axis=0), points.max(axis=0)
    diagonal = np.linalg.norm(upper - lower)
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Expected a finite, non-degenerate mesh.")
    return (points - (lower + upper) / 2) / diagonal


def score_mesh(prediction, target, transform):
    predicted = normalize_bbox(sample_surface(prediction))
    reference = sample_surface(target) @ transform[:3, :3].T + transform[:3, 3]
    reference = normalize_bbox(reference)
    matrix, aligned, cost = trimesh.registration.icp(
        predicted,
        reference,
        max_iterations=20,
        scale=False,
        reflection=False,
        translation=True,
    )
    distances = (
        cKDTree(reference).query(aligned)[0],
        cKDTree(aligned).query(reference)[0],
    )
    return {
        "chamfer_l1": float((distances[0].mean() + distances[1].mean()) / 2),
        "icp_matrix": matrix.tolist(),
        "icp_cost": float(cost),
    }


def main(*, infer_module="tianyi.models.one2345.infer"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/one2345_gso"))
    output = parser.parse_args().output_dir
    rows = []
    for index, fixture, directory in prepare_registered_rgb(output, 3):
        seed = 42 + index
        subprocess.run(
            [
                sys.executable,
                "-m",
                infer_module,
                "--image",
                directory / "input.png",
                "--output-dir",
                directory,
                "--seed",
                str(seed),
            ],
            check=True,
        )
        scores = score_mesh(
            directory / "mesh.ply",
            directory / "reference.obj",
            np.asarray(fixture["gt_transform"]),
        )
        rows.append({"object_key": fixture["object_key"], "seed": seed, **scores})

    result = {
        "sample_count": len(rows),
        "mean_chamfer_l1": float(np.mean([row["chamfer_l1"] for row in rows])),
        "results": rows,
    }
    (output / "metrics.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
