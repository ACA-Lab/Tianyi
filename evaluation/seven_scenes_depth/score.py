"""Evaluate the model's predicted depths against the Kinect depth maps."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.seven_scenes_depth.data import frames


def score_depth(prediction, target):
    with Image.open(target) as image:
        reference = np.asarray(image, dtype=np.float32) / 1000
    height, width = reference.shape
    prediction = np.asarray(
        Image.fromarray(prediction).resize((width, height), Image.Resampling.BILINEAR)
    )
    mask = (
        np.isfinite(reference)
        & np.isfinite(prediction)
        & (reference > 0)
        & (prediction > 0)
    )
    reference, prediction = reference[mask], prediction[mask]
    scale = float(np.median(reference) / np.median(prediction))
    return {
        "valid_pixels": int(mask.sum()),
        "median_scale": scale,
        "absrel": float(np.mean(np.abs(prediction * scale - reference) / reference)),
    }


def main(inference=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ids = (0, 10)
    inputs = frames(ids, args.output_dir / "inputs")
    if inference is None:
        inference = import_module(f"tianyi.models.{args.model}.infer")
    arrays = inference.infer_scene(inference.load_model(), [rgb for rgb, _ in inputs])
    np.savez_compressed(args.output_dir / "geometry.npz", **arrays)
    predictions = inference.depth_maps(arrays)
    rows = [
        {"frame": frame, **score_depth(predictions[i], inputs[i][1])}
        for i, frame in enumerate(ids)
    ]
    metrics = {
        "frames": rows,
        "mean_absrel": float(np.mean([row["absrel"] for row in rows])),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
