"""Measure nearest-neighbor distances in the model's normalized mesh coordinates."""

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

POINTS = 20_000
SEED = 42
THRESHOLD = 0.01


def sample_surface(mesh):
    rng = np.random.default_rng(SEED)
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    area = np.linalg.norm(np.cross(first, second), axis=1) / 2
    indices = rng.choice(len(triangles), POINTS, p=area / area.sum())
    u, v = rng.random(POINTS), rng.random(POINTS)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return (
        triangles[indices, 0]
        + u[:, None] * first[indices]
        + v[:, None] * second[indices]
    )


def score(generated, reference, normalization):
    center = np.asarray(normalization["center"], dtype=np.float32)
    reference.vertices = (
        (reference.vertices - center) / normalization["radius"] * 0.9995
    )
    predicted_points = sample_surface(generated)
    reference_points = sample_surface(reference)
    forward = cKDTree(reference_points).query(predicted_points)[0]
    backward = cKDTree(predicted_points).query(reference_points)[0]
    precision = float((forward < THRESHOLD).mean())
    recall = float((backward < THRESHOLD).mean())
    fscore = (
        2 * precision * recall / (precision + recall) if precision + recall else 0.0
    )
    return {
        "bidirectional_nn_euclidean_mean": float(
            (forward.mean() + backward.mean()) / 2
        ),
        "precision_at_0.01": precision,
        "recall_at_0.01": recall,
        "fscore_at_0.01": fscore,
        "sample_points_each": POINTS,
        "seed": SEED,
    }


def main():
    root = Path("/outputs")
    generated = trimesh.load(root / "generated.obj", force="mesh", process=False)
    reference = trimesh.load(root / "reference.obj", force="mesh", process=False)
    normalization = json.loads((root / "generated.normalization.json").read_text())
    result = score(generated, reference, normalization)
    output = json.dumps(result, indent=2) + "\n"
    (root / "metrics.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
