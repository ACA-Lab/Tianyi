"""Score and aggregate the two ECCC wind components over the 100 test grids."""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from evaluation.eccc_wind.evaluate import COUNT

VARIABLES = ("UUWE", "VVSN")
GRID_SHAPE = (2, 1280, 2528)


def score_grid(prediction, target):
    if prediction.shape != GRID_SHAPE or target.shape != GRID_SHAPE:
        raise ValueError(f"Expected two complete wind grids with shape {GRID_SHAPE}")
    result = {}
    for name, predicted, actual in zip(VARIABLES, prediction, target, strict=True):
        valid = np.isfinite(predicted) & np.isfinite(actual)
        p = predicted[valid].astype(np.float64)
        y = actual[valid].astype(np.float64)
        if not len(p):
            raise ValueError(f"No finite wind values for {name}")
        diff = p - y
        p_centered, y_centered = p - p.mean(), y - y.mean()
        scale = np.sqrt(np.dot(p_centered, p_centered) * np.dot(y_centered, y_centered))
        result[name] = {
            "n_valid_pixels": len(p),
            "rmse": float(np.sqrt(np.mean(diff**2))),
            "mae": float(np.mean(np.abs(diff))),
            "bias": float(np.mean(diff)),
            "spatial_pearson_r": float(np.dot(p_centered, y_centered) / scale)
            if scale
            else None,
        }
    return result


def aggregate(records):
    records = sorted(records, key=lambda record: int(record["official_test_index"]))
    indices = [int(record["official_test_index"]) for record in records]
    if indices != list(range(COUNT)):
        raise ValueError("Scores must cover ECCC test rows 0 through 99 exactly once")
    variables = {}
    for name in VARIABLES:
        samples = [record["metrics"][name] for record in records]
        pixels = sum(sample["n_valid_pixels"] for sample in samples)
        scores = {"units": "m/s", "valid_pixels_total": pixels}
        for metric in ("rmse", "mae", "bias", "spatial_pearson_r"):
            values = [
                sample[metric] for sample in samples if sample[metric] is not None
            ]
            scores[f"mean_sample_{metric}"] = (
                statistics.mean(values) if values else None
            )
            scores[f"std_sample_{metric}"] = (
                statistics.stdev(values) if len(values) > 1 else None
            )
        weighted_mse = (
            sum(s["rmse"] ** 2 * s["n_valid_pixels"] for s in samples) / pixels
        )
        scores["pixel_weighted_rmse"] = math.sqrt(weighted_mse)
        for metric in ("mae", "bias"):
            scores[f"pixel_weighted_{metric}"] = (
                sum(sample[metric] * sample["n_valid_pixels"] for sample in samples)
                / pixels
            )
        variables[name] = scores
    return {"sample_count": COUNT, "variables": variables}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = [
        json.loads(path.read_text()) for path in sorted(args.scores.glob("*.json"))
    ]
    output = json.dumps(aggregate(records), indent=2) + "\n"
    args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
