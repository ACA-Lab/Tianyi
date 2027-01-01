"""Read BrickGPT connectivity from a StableText2Brick metrics file."""

import argparse
import json
from decimal import Decimal
from pathlib import Path


def connectivity_rate(metrics):
    """Check the reported rate against the 25 individual connectivity decisions.

    >>> samples = [{"valid": True, "connected": i < 24} for i in range(25)]
    >>> connectivity_rate({"value": 0.96, "valid_structure_rate": 1, "samples": samples})
    Decimal('0.96')
    """
    samples = metrics["samples"]
    if len(samples) != 25 or any(type(row["connected"]) is not bool for row in samples):
        raise ValueError("Expected 25 StableText2Brick connectivity decisions")
    count = sum(row["connected"] for row in samples)
    rate = Decimal(count) / len(samples)
    if rate != Decimal(str(metrics["value"])):
        raise ValueError("Connectivity rate disagrees with the per-sample decisions")
    return rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    print(connectivity_rate(json.loads(args.metrics.read_bytes())))


if __name__ == "__main__":
    main()
