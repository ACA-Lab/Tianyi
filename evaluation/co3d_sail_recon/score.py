"""Score relative camera pose over 28 view pairs per CO3D scene."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def pose_auc(predicted, reference):
    rotation_errors, translation_errors = [], []
    for first, second in combinations(range(len(reference)), 2):
        ref = reference[first] @ np.linalg.inv(reference[second])
        pred = predicted[first] @ np.linalg.inv(predicted[second])
        rotation = pred[:3, :3].T @ ref[:3, :3]
        rotation_errors.append(
            np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
        )

        a, b = ref[:3, 3], pred[:3, 3]
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        if norm_a < 1e-12 or norm_b < 1e-12:
            translation_errors.append(1e6)
        else:
            angle = np.degrees(
                np.arccos(np.clip(np.dot(a, b) / (norm_a * norm_b), -1, 1))
            )
            translation_errors.append(min(angle, 180 - angle))

    errors = np.maximum(rotation_errors, translation_errors)
    histogram, _ = np.histogram(errors, bins=np.arange(31))
    return {
        "pairs": len(errors),
        "rotation_mean_deg": float(np.mean(rotation_errors)),
        "translation_mean_deg": float(np.mean(translation_errors)),
        "auc30": float(np.cumsum(histogram.astype(float) / len(errors)).mean()),
        "max_error_median_deg": float(np.median(errors)),
    }


def load_poses(path, field):
    with np.load(path) as data:
        poses = data[field]
    if poses.shape != (8, 3, 4) or not np.isfinite(poses).all():
        raise ValueError(f"Expected eight finite 3×4 camera poses in {path}")
    result = np.repeat(np.eye(4)[None], len(poses), axis=0)
    result[:, :3] = poses
    return result


def score(predictions, ground_truth):
    with (Path(__file__).parents[1] / "co3d_pose/scenes.json").open() as file:
        scenes = json.load(file)
    rows = []
    for name in sorted(scenes):
        reference = load_poses(ground_truth / f"{name}.npz", "extrinsics_w2c")
        predicted = load_poses(predictions / f"{name}.npz", "poses_w2c")
        rows.append({"scene": name, **pose_auc(predicted, reference)})
    return {
        "scene_count": len(rows),
        "pair_count_total": sum(row["pairs"] for row in rows),
        "auc30_equal_scene_mean": float(np.mean([row["auc30"] for row in rows])),
        "scenes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = score(args.predictions, args.ground_truth)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["auc30_equal_scene_mean"])


if __name__ == "__main__":
    main()
