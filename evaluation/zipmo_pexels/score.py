"""Score sparse trajectories with the authors' open-domain metrics."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from scripts.eval import compute_metrics

POKE_COUNTS = (1, 2, 4, 8, 16)
METRICS = (
    "Min_MSE",
    "Mean_MSE",
    "MeanT_MSE",
    "EPE",
    "std_diversity",
    "diversity_pairwise",
)


def score(results):
    if len(results) != 10:
        raise ValueError("Expected ten Pexels clips")
    for name, entry in results.items():
        reference = entry["gt"]["tracks"]
        if reference.shape != (40, 64, 2) or not torch.isfinite(reference).all():
            raise ValueError(f"Invalid reference tracks for {name}")
        for count in POKE_COUNTS:
            tracks = torch.stack(entry[f"zipmo-{count}_pokes"]["tracks"])
            if tracks.shape != (4, 40, 64, 2) or not torch.isfinite(tracks).all():
                raise ValueError(f"Invalid tracks for {name} with {count} pokes")

    metrics, _ = compute_metrics(results, inpaint_nans=False, k=4)
    summary = {}
    for name, entry in metrics.items():
        rows = entry["metrics"]["results"]
        normalized = entry["metrics"]["results_normalized"]
        summary[name] = {
            "mean": {key: mean(row[key][0] for row in rows) for key in METRICS},
            "normalized_mean": {
                key: mean(row[key][0] for row in normalized) for key in METRICS[:3]
            },
            "per_video": [
                {
                    "video": row["video_name"][0],
                    **{key: row[key][0] for key in METRICS},
                    **{f"normalized_{key}": norm[key][0] for key in METRICS[:3]},
                }
                for row, norm in zip(rows, normalized, strict=True)
            ],
        }
    return {
        "min_mse_at_4_pokes": summary["zipmo-4_pokes"]["mean"]["Min_MSE"],
        "by_condition": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = torch.load(args.predictions, map_location="cpu", weights_only=True)
    metrics = score(results)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["min_mse_at_4_pokes"])


if __name__ == "__main__":
    main()
