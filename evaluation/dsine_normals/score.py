"""Compute NYUv2 mean angular error from valid reference normals."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.dsine_nyuv2.data import frames
from tianyi.models.dsine.infer import load_model, predict


def angle_errors(predicted, target):
    rgb = np.asarray(target.convert("RGB"))
    valid = rgb.sum(axis=2) > 0
    ref = rgb.astype(np.float32) / 255 * 2 - 1
    lengths = np.linalg.norm(predicted, axis=2) * np.linalg.norm(ref, axis=2)
    cosine = (predicted * ref).sum(axis=2)[valid] / lengths[valid]
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["dsine"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(device)
    means = []
    with (args.output_dir / "frames.jsonl").open("w") as log:
        for index, (image, normal, intrins) in frames("rgb", "normal", "intrins"):
            with Image.open(image) as rgb:
                pred = predict(model, rgb, np.load(intrins))
            np.save(args.output_dir / f"{index:06d}_normal.npy", pred)
            with Image.open(normal) as reference:
                errors = angle_errors(pred, reference)
            mean = float(errors.mean(dtype=np.float64))
            row = {
                "frame": index,
                "valid_pixels": len(errors),
                "mean_degrees": mean,
                "median_degrees": float(np.median(errors)),
            }
            log.write(json.dumps(row) + "\n")
            means.append(mean)
    result = {"frames": len(means), "mean_degrees": math.fsum(means) / len(means)}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
