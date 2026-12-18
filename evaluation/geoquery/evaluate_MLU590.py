"""Evaluate GeoQuery on 35 held-out Kitchen views."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("geoquery",))
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/geoquery-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--geoquery",
            "-m",
            "evaluation.geoquery.evaluate",
            "--device",
            "mlu",
            "--output",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
