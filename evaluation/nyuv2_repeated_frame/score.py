"""Align the MonST3R point-map depth to the NYUv2 reference for frame 000001."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.dsine_nyuv2.data import frames
from evaluation.nyuv2 import labeled_frames


def depth_metrics(points, ground_truth):
    depth = points[..., 2]
    resized = Image.fromarray(ground_truth.astype(float)).resize(
        (depth.shape[1], depth.shape[0]), Image.Resampling.NEAREST
    )
    reference = np.asarray(resized)
    valid = np.isfinite(depth) & np.isfinite(reference) & (depth > 0) & (reference > 0)
    x, y = depth[valid], reference[valid]
    design = np.stack([x, np.ones_like(x)], axis=1)
    scale, shift = np.linalg.lstsq(design, y, rcond=None)[0]
    error = scale * x + shift - y
    return {
        "valid_pixels": int(valid.sum()),
        "scale": float(scale),
        "shift": float(shift),
        "absrel": float(np.mean(np.abs(error) / y)),
        "rmse_m": float(np.sqrt(np.mean(error * error))),
    }


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["monst3r"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inference = import_module(f"{model_package}.{args.model}.infer")
    index, (frame,) = next(frames("rgb", only=1))
    points, confidence = inference.predict(inference.load_model(), frame, frame)
    np.savez_compressed(
        args.output_dir / "pointmaps.npz", pts3d=points, confidence=confidence
    )
    with labeled_frames() as dataset:
        metrics = depth_metrics(points, dataset["depths"][index].T)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
