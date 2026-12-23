import argparse
import json
import pickle

import numpy as np
import trimesh
from scipy.spatial import cKDTree

SEED = 417
SAMPLE_COUNT = 100_000
F_SCORE_THRESHOLD = np.linspace(1 / 144, 2, 1000)[10]


def nearest(source, source_normals, target, target_normals):
    distances, indices = cKDTree(target).query(source)
    source_normals = source_normals / np.linalg.norm(
        source_normals, axis=1, keepdims=True
    )
    target_normals = target_normals / np.linalg.norm(
        target_normals, axis=1, keepdims=True
    )
    agreement = np.abs((source_normals * target_normals[indices]).sum(axis=1))
    return distances, agreement


def score(mesh_path, sample_path):
    with open(sample_path, "rb") as source:
        sample = pickle.load(source)
    prediction = trimesh.load(mesh_path, force="mesh", process=False)
    bounds = float(np.max(np.asarray(sample["bounds"])))
    # Reapply dataset normalization before the author's metric scaling.
    scale = (0.9 / bounds) * (2 * bounds)
    predicted = trimesh.Trimesh(
        vertices=np.asarray(prediction.vertices) * scale,
        faces=prediction.faces,
        process=False,
    )
    reference = trimesh.Trimesh(
        vertices=np.asarray(sample["mesh_vertices"]) * scale,
        faces=np.asarray(sample["mesh_faces"]),
        process=False,
    )

    np.random.seed(SEED)
    predicted_pts, predicted_faces = predicted.sample(SAMPLE_COUNT, return_index=True)
    target_pts, target_faces = reference.sample(SAMPLE_COUNT, return_index=True)
    predicted_normals = predicted.face_normals[predicted_faces]
    target_normals = reference.face_normals[target_faces]
    forward, forward_normals = nearest(
        target_pts, target_normals, predicted_pts, predicted_normals
    )
    backward, backward_normals = nearest(
        predicted_pts, predicted_normals, target_pts, target_normals
    )
    recall = (forward <= F_SCORE_THRESHOLD).mean()
    precision = (backward <= F_SCORE_THRESHOLD).mean()
    return {
        "chamfer_l1": float((forward.mean() + backward.mean()) / 2),
        "normal_consistency": float(
            (forward_normals.mean() + backward_normals.mean()) / 2
        ),
        "f_score": float(2 * precision * recall / (precision + recall + 1e-5)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Score a ShapeR mesh against its trusted reference sample."
    )
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--sample", required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.mesh, args.sample), indent=2))


if __name__ == "__main__":
    main()
