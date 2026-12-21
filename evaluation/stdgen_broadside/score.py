"""Measure StdGEN surface distance with the frozen global alignment."""

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

MANIFEST = Path(__file__).with_name("fixtures.json")

MODEL_TO_REFERENCE = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


def sample_surface(mesh, seed):
    triangles = mesh.vertices[mesh.faces]
    area = (
        np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        )
        * 0.5
    )
    valid = np.isfinite(area) & (area > 1e-14)
    triangles, area = triangles[valid], area[valid]
    rng = np.random.default_rng(seed)
    selected = triangles[
        rng.choice(len(triangles), size=30_000, replace=True, p=area / area.sum())
    ]
    r1, r2 = np.sqrt(rng.random(30_000))[:, None], rng.random(30_000)[:, None]
    return (
        (1 - r1) * selected[:, 0]
        + r1 * (1 - r2) * selected[:, 1]
        + r1 * r2 * selected[:, 2]
    )


def distances(reference, prediction):
    vertices = prediction.vertices @ MODEL_TO_REFERENCE.T
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    scale = np.ptp(reference.vertices[:, 2]) / (high[2] - low[2])
    aligned = (vertices - (low + high) * 0.5) * scale + reference.bounds.mean(axis=0)
    mesh = trimesh.Trimesh(vertices=aligned, faces=prediction.faces, process=False)
    real, generated = sample_surface(reference, 1234), sample_surface(mesh, 5678)
    return cKDTree(generated).query(real, workers=-1)[0], cKDTree(real).query(
        generated, workers=-1
    )[0]


def main():
    output = Path("/outputs")
    metrics = []
    for row in json.loads(MANIFEST.read_text()):
        name = row["name"]
        ref = trimesh.load(
            output / "fixtures" / name / "reference.obj", force="mesh", process=False
        )
        pred = trimesh.load(
            output / "generated" / name / "character.glb", force="mesh", process=False
        )
        first, second = distances(ref, pred)
        metrics.append(
            {
                "sample": name,
                "chamfer_l1_m": float((first.mean() + second.mean()) / 2),
                "surface_coverage_2cm": float(
                    ((first <= 0.02).mean() + (second <= 0.02).mean()) / 2
                ),
            }
        )
    result = {
        "chamfer_l1_m": float(np.mean([row["chamfer_l1_m"] for row in metrics])),
        "samples": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
