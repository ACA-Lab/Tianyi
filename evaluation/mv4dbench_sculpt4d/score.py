"""Score Sculpt4D meshes on the frozen five-asset MV4DBench subset."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

FIXTURES = Path(__file__).with_name("fixtures.json")
POINTS = 10000
# Inverse of Sculpt4D's training-data rotation, applied to row vectors.
AXIS = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def score_frame(mesh_path, target, seed):
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if (
        not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
        or not np.isfinite(mesh.area_faces).all()
    ):
        raise ValueError(f"Invalid mesh at {mesh_path}")
    np.random.seed(seed)
    points, _ = trimesh.sample.sample_surface(mesh, POINTS)
    prediction = points @ AXIS

    target = np.asarray(target[:, :3], dtype=np.float32)
    indices = np.random.default_rng(seed).choice(len(target), POINTS, replace=False)
    reference = target[indices]
    forward = cKDTree(reference).query(prediction, workers=1)[0].mean()
    backward = cKDTree(prediction).query(reference, workers=1)[0].mean()
    return {
        "prediction_to_gt": float(forward),
        "gt_to_prediction": float(backward),
        "chamfer_l1": float((forward + backward) / 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    args = parser.parse_args()

    assets = []
    fixtures = json.loads(FIXTURES.read_text())
    for position, entry in enumerate(fixtures):
        asset = entry["asset"]
        ground_truth = np.load(
            args.folder / "dataset" / asset / "gt_surfaces.npy", mmap_mode="r"
        )
        frames = []
        for frame, (source, row) in enumerate(
            zip(entry["frames"], entry["gt_rows"], strict=True)
        ):
            mesh = args.folder / "generated" / asset / f"frame_{frame:04d}.obj"
            seed = 42000 + 100 * position + frame
            result = score_frame(mesh, ground_truth[row], seed)
            frames.append(
                {"output_frame": frame, "source_frame": source, "gt_row": row, **result}
            )
        assets.append(
            {
                "asset": asset,
                "frames": frames,
                "mean_chamfer_l1": float(
                    np.mean([row["chamfer_l1"] for row in frames])
                ),
            }
        )
    report = {
        "mean_chamfer_l1": float(np.mean([row["mean_chamfer_l1"] for row in assets])),
        "frame_count": sum(len(row["frames"]) for row in assets),
        "assets": assets,
    }
    (args.folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["mean_chamfer_l1"])


if __name__ == "__main__":
    main()
