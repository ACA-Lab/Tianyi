"""Run the 100-sample Terra-4M USGS distribution evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/terra_4m"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models/terra_4m/run.sh",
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
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-usgs",
            "python",
            "-m",
            "evaluation.usgs_terrain.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
