"""Reproduce the 100-sample ECCC wind downscaling evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.a100_shards import run_shards

ROOT = Path(__file__).resolve().parents[2]
COUNT = 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eccc_wind"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run([launcher, "a100-cu124-granite-wxc", "--build-only"], check=True)
    if args.score_only:
        subprocess.run(
            [
                launcher,
                "a100-cu124-granite-wxc-cpu",
                "python",
                "-m",
                "evaluation.eccc_wind.worker",
                "--start",
                "0",
                "--count",
                str(COUNT),
                "--output-dir",
                "/outputs/generated",
                "--score-only",
            ],
            env=env,
            check=True,
        )
    else:
        run_shards(
            ROOT / "evaluation/eccc_wind/run_worker.sh", env, COUNT, interleaved=True
        )
    subprocess.run(
        [
            launcher,
            "a100-cu124-granite-wxc-cpu",
            "python",
            "-m",
            "evaluation.eccc_wind.score",
            "--scores",
            "/outputs/generated/scores",
            "--output",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
