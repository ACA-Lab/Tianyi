"""Evaluate Terra-4M on MLU590 with the fixed USGS heightmaps."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("terra_4m",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "kid100_mlu590"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}

    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
                "--count",
                "100",
                "--seed",
                "42",
                "--output-dir",
                "/outputs/generated",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--terra-score",
            "-m",
            "evaluation.usgs_terrain.score",
            "--device",
            "mlu:0",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
