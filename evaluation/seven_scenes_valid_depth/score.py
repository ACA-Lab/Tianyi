"""Measure symmetric nearest-neighbor distances against positive Kinect depths."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from evaluation.seven_scenes_depth.data import frames
from evaluation.seven_scenes_points.score import finite_points, kinect_points


def score_map(points, target):
    reference = finite_points(kinect_points(target))
    reference = reference[reference[:, 2] > 0]
    prediction = finite_points(points)
    scale = float(
        np.median(np.linalg.norm(reference, axis=1))
        / np.median(np.linalg.norm(prediction, axis=1))
    )
    estimated, target_points = prediction[::10] * scale, reference[::10]
    forward = float(cKDTree(target_points).query(estimated)[0].mean())
    backward = float(cKDTree(estimated).query(target_points)[0].mean())
    return {
        "finite_predicted_points": len(prediction),
        "valid_reference_points": len(reference),
        "median_scale": scale,
        "prediction_to_reference_m": forward,
        "reference_to_prediction_m": backward,
        "chamfer_m": (forward + backward) / 2,
    }


def main(predict=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    ids = (0, 10)
    pairs = frames(ids, args.output_dir / "inputs")
    if predict is None:
        predict = import_module(f"tianyi.models.{args.model}.infer").infer_scene
    arrays = predict([rgb for rgb, _ in pairs])
    np.savez_compressed(args.output_dir / "point_maps.npz", **arrays)
    rows = [
        {"frame": frame, **score_map(arrays["points"][i], pairs[i][1])}
        for i, frame in enumerate(ids)
    ]
    metrics = {
        "frames": rows,
        "mean_chamfer_m": float(np.mean([row["chamfer_m"] for row in rows])),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
