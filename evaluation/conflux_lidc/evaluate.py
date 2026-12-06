"""Reproduce the 100-volume ConFlux evaluation on external LIDC-IDRI CT scans."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.conflux_lidc.protocol import COUNT

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/conflux/lidc100")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    launcher = ROOT / "scripts/run_a100.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                launcher,
                "a100-cu124-conflux-prep",
                "python",
                "-m",
                "evaluation.conflux_lidc.prepare",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/models/conflux/run.sh",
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
                str(COUNT),
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            launcher,
            "a100-cu124-conflux-score",
            "python",
            "-m",
            "evaluation.conflux_lidc.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
