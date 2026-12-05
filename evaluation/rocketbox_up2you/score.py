"""Score the eight reconstructed meshes with the Rocketbox geometry proxy."""

import json
import math
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluation.rocketbox_up2you.prepare import HEIGHT_M, load_meshes
from evaluation.rocketbox_up2you.protocol import SAMPLES


def sample_points(mesh, seed):
    low, high = mesh.bounds
    mesh.apply_translation(-(low + high) / 2)
    mesh.apply_scale(HEIGHT_M / (high[1] - low[1]))
    return trimesh.sample.sample_surface(mesh, 10_000, seed=seed)[0]


def symmetric_mse(predicted, reference):
    forward = cKDTree(reference).query(predicted)[0]
    backward = cKDTree(predicted).query(reference)[0]
    return float((np.square(forward).mean() + np.square(backward).mean()) / 2)


def score(predicted, reference, seed):
    target_mesh = trimesh.util.concatenate(load_meshes(reference))
    generated_mesh = trimesh.load(predicted, force="mesh", process=False)
    target = sample_points(target_mesh, seed)
    candidates = sample_points(generated_mesh, seed + 1000)
    results = []
    for angle in (0, 90, 180, 270):
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        transform = np.eye(4)
        transform[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        _, aligned, _ = trimesh.registration.icp(
            candidates,
            target,
            initial=transform,
            threshold=1e-6,
            max_iterations=80,
            reflection=False,
            translation=True,
            scale=False,
        )
        results.append((symmetric_mse(aligned, target), angle))
    distance, angle = min(results)
    return {"symmetric_chamfer_l2_m2": distance, "initial_yaw_degrees": angle}


def main():
    root = Path("/outputs")
    rows = []
    for index, (identity, _) in enumerate(SAMPLES):
        path = root / "generated" / identity / "meshes/result_clr.obj"
        reference = root / "dataset/engine" / identity / f"{identity}.glb"
        rows.append({"sample": identity, **score(path, reference, 4200 + index)})
    distances = [row["symmetric_chamfer_l2_m2"] for row in rows]
    report = {
        "score_mean": float(np.mean(distances)),
        "score_median": float(np.median(distances)),
        "samples": rows,
    }
    output = json.dumps(report, indent=2) + "\n"
    (root / "metrics.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
