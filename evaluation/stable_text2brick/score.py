"""Report the share of connected BrickGPT structures."""

import argparse
import json
from pathlib import Path


def connectivity_rate(samples):
    return sum(row["connected"] for row in samples) / len(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())
    samples = metrics["samples"]
    if len(samples) != 25 or connectivity_rate(samples) != metrics["value"]:
        parser.error("Expected the connectivity rate for all 25 structures")
    print(metrics["value"])
