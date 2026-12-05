"""Score semantic-matched squared Chamfer distances for seven CubePart meshes."""

import io
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluation.partobjaverse_cubepart.fixture import PARTS, UID


def ground_truth(directory):
    mesh = trimesh.load(directory / f"{UID}.glb")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    labels = np.load(directory / f"{UID}.npy", allow_pickle=False)
    if labels.shape != (len(mesh.faces),) or not np.array_equal(
        np.unique(labels), np.arange(len(PARTS))
    ):
        raise ValueError("Face labels do not match the PartObjaverse-Tiny mesh")
    for index in range(len(PARTS)):
        part = mesh.submesh(
            [np.flatnonzero(labels == index)], append=True, repair=False
        )
        # Match the archived OBJ precision before sampling the surfaces.
        obj = io.BytesIO(part.export(file_type="obj").encode())
        yield trimesh.load(obj, file_type="obj", force="mesh", process=False)


def normalize(parts):
    low, high = trimesh.util.concatenate(parts).bounds
    center = (low + high) / 2
    scale = 2 / (high - low).max()
    return [
        trimesh.Trimesh(
            vertices=(part.vertices - center) * scale, faces=part.faces, process=False
        )
        for part in parts
    ]


def score(directory):
    target = normalize(list(ground_truth(directory / "dataset")))
    predicted = normalize(
        [
            trimesh.load(
                directory
                / "generated"
                / f"part_{index:02d}_{name.replace(' ', '_')}.glb",
                force="mesh",
                process=False,
            )
            for index, name in enumerate(PARTS)
        ]
    )
    scores = []
    for index, (name, reference, output) in enumerate(
        zip(PARTS, target, predicted, strict=True)
    ):
        first, _ = trimesh.sample.sample_surface(reference, 10_000, seed=1000 + index)
        second, _ = trimesh.sample.sample_surface(output, 10_000, seed=2000 + index)
        toward_reference = cKDTree(first).query(second)[0]
        toward_output = cKDTree(second).query(first)[0]
        value = (
            np.square(toward_reference).mean() + np.square(toward_output).mean()
        ) / 2
        scores.append({"part": name, "symmetric_chamfer_squared": float(value)})
    return {
        "sample_count": 1,
        "parts": scores,
        "value": float(np.mean([row["symmetric_chamfer_squared"] for row in scores])),
    }


if __name__ == "__main__":
    output = Path("/outputs")
    result = json.dumps(score(output), indent=2) + "\n"
    (output / "metrics.json").write_text(result)
    print(result, end="")
