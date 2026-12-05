"""Prepare the sampled GSO point cloud and score the reconstructed mesh."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def prepare_points(reference):
    positions, _ = trimesh.sample.sample_surface(reference, 2048, seed=0)
    positions = positions.astype(np.float32)
    neighbor_ids = cKDTree(positions).query(positions, k=20)[1]
    neighbors = positions[neighbor_ids]
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    normals = np.linalg.svd(centered, full_matrices=False)[2][:, -1, :]
    return np.tile(np.column_stack((positions, normals)), (2, 1))


def normalize(vertices):
    centered = np.asarray(vertices) - vertices.mean(axis=0)
    return centered / np.sqrt(np.mean(np.sum(centered**2, axis=1)))


def score(generated, reference):
    candidate = normalize(generated.vertices)
    target = normalize(reference.vertices)
    forward = cKDTree(target).query(candidate)[0]
    backward = cKDTree(candidate).query(target)[0]
    pred_to_ref = float(np.mean(forward**2))
    ref_to_pred = float(np.mean(backward**2))
    return {
        "chamfer_l2_mean": (pred_to_ref + ref_to_pred) / 2,
        "pred_to_gt_l2_mean": pred_to_ref,
        "gt_to_pred_l2_mean": ref_to_pred,
        "vertices": len(generated.vertices),
        "faces": len(generated.faces),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    args = parser.parse_args()

    root = Path("/outputs")
    reference = trimesh.load(root / "reference.obj", force="mesh", process=False)
    if args.action == "prepare":
        np.save(root / "points.npy", prepare_points(reference), allow_pickle=False)
        return
    generated = trimesh.load(root / "generated.obj", force="mesh", process=False)
    output = json.dumps(score(generated, reference), indent=2) + "\n"
    (root / "metrics.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
