"""Score median-scale-aligned point maps from the two-frame 7-Scenes protocol."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from evaluation.seven_scenes_depth.data import frames


def kinect_points(depth_path):
    with Image.open(depth_path) as image:
        meters = np.asarray(image, dtype=np.float32) / 1000
    depth = np.asarray(
        Image.fromarray(meters).resize((224, 224), Image.Resampling.NEAREST)
    )
    y, x = np.mgrid[:224, :224]
    fx, fy = 585 * 224 / 640, 585 * 224 / 480
    cx, cy = 320 * 224 / 640, 240 * 224 / 480
    return np.stack(((x - cx) * depth / fx, (y - cy) * depth / fy, depth), axis=-1)


def finite_points(array):
    points = array.reshape(-1, 3)
    return points[np.isfinite(points).all(axis=1)]


def score_map(point_map, depth_path):
    reference = finite_points(kinect_points(depth_path))
    prediction = finite_points(point_map)
    scale = np.median(np.linalg.norm(reference, axis=1)) / np.median(
        np.linalg.norm(prediction, axis=1)
    )
    estimated, target = (prediction.astype(np.float64) * scale)[::10], reference[::10]
    forward = cKDTree(target).query(estimated)[0].mean()
    backward = cKDTree(estimated).query(target)[0].mean()
    return {
        "finite_predicted_points": len(prediction),
        "finite_reference_points": len(reference),
        "median_scale": float(scale),
        "chamfer_m": float((forward + backward) / 2),
    }


def main(predict=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence", choices=("seq-01", "seq-03"))
    args = parser.parse_args()
    inference = import_module(f"tianyi.models.{args.model}.infer")
    config = json.loads(Path(inference.__file__).with_name("config.json").read_text())
    selected_sequences = [args.sequence] if args.sequence else config["sequences"]
    predict = predict or inference.infer_scene
    frame_ids = (0, 10)
    sequences = {}
    for sequence in selected_sequences:
        pairs = frames(frame_ids, args.output_dir / "inputs", sequence)
        arrays = predict([rgb for rgb, _ in pairs])
        np.savez_compressed(args.output_dir / f"{sequence}.npz", **arrays)
        rows = [
            {"frame": frame, **score_map(arrays[f"points{i}"], pairs[i][1])}
            for i, frame in enumerate(frame_ids)
        ]
        sequences[sequence] = {
            "frames": rows,
            "mean_chamfer_m": float(np.mean([row["chamfer_m"] for row in rows])),
        }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(sequences, indent=2) + "\n"
    )
    print(json.dumps(sequences))


if __name__ == "__main__":
    main()
