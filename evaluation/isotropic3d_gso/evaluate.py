"""Optimize Isotropic3D on the frozen GSO view and score the turntable."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/isotropic3d_gso")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-isotropic3d-data",
            "python",
            "-m",
            "evaluation.isotropic3d_gso.fixture",
        ],
        env=env,
        check=True,
    )
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models/isotropic3d/run.sh",
                "--image",
                "/outputs/fixture/input.png",
                "--output-dir",
                "/outputs/generated",
                "--seed",
                "42",
                "--steps",
                "1000",
                "--guidance-transition",
                "80",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.isotropic3d_gso.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
