"""Predict a Seattle surface model and compute its aligned DSM error."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(runner, cpu, **environment):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sat3dgen_dsm"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **environment, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run([*cpu, "evaluation.sat3dgen_dsm.fixture"], env=env, check=True)
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "--image",
                "/outputs/fixture/satellite.png",
                "--output-dir",
                "/outputs/generated",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.sat3dgen_dsm.score"], env=env, check=True)


def main():
    evaluate(
        ROOT / "tianyi/models/sat3dgen/run.sh",
        [ROOT / "scripts/run_a100.sh", "a100-cu124-sat3dgen-cpu", "python", "-m"],
    )


if __name__ == "__main__":
    main()
