"""Measure tri-planar FID for 100 ConFlux volumes on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["conflux"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/conflux/lidc100-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_mlu590.sh"

    def run_cpu(module):
        subprocess.run(
            [launcher, "--conflux-cpu", "-m", f"evaluation.conflux_lidc.{module}"],
            env=env,
            check=True,
        )

    if not args.score_only:
        run_cpu("prepare")
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
                "--finding",
                "Cardiomegaly",
                "--finding",
                "Pleural effusion",
                "--sex",
                "M",
                "--age",
                "60-69",
                "--kernel",
                "Br40f",
                "--steps",
                "50",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    run_cpu("score")


if __name__ == "__main__":
    main()
