"""Score the first point map's z-coordinate on the Chess test sequence."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.seven_scenes_depth.data import frames


def score_reference(points, target):
    with Image.open(target) as image:
        raw = np.asarray(image)
    meters = np.where((raw > 0) & (raw < 65535), raw, 0).astype(np.float32) / 1000
    resized = Image.fromarray(meters).resize((299, 224), Image.Resampling.NEAREST)
    depth = np.asarray(resized)[:, 37:261]
    pred = points[0, :, :, 2]
    mask = np.isfinite(depth) & (depth > 0) & np.isfinite(pred) & (pred > 0)
    y, x = depth[mask], pred[mask]
    scale = float(np.median(y / x))
    x = x * scale
    return {
        "absrel": float(np.mean(np.abs(x - y) / y)),
        "delta1": float(np.mean(np.maximum(x / y, y / x) < 1.25)),
        "scale": scale,
        "scored_pixels": int(mask.sum()),
        "valid_gt_pixels": int((np.isfinite(depth) & (depth > 0)).sum()),
    }


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["mv_dust3r"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inference = import_module(f"{model_package}.{args.model}.infer")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    views = frames(range(0, 80, 10), args.output_dir / "inputs")
    arrays = inference.infer_scene(inference.load_model(), [rgb for rgb, _ in views])
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    scores = score_reference(arrays["reference_pts3d"], views[0][1])
    (args.output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
