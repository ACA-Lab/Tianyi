"""Predict a Seattle surface model and compute its aligned DSM error."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sat3dgen_dsm"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu = [ROOT / "scripts/run_a100.sh", "a100-cu124-sat3dgen-cpu", "python", "-m"]
    subprocess.run([*cpu, "evaluation.sat3dgen_dsm.fixture"], env=env, check=True)
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models/sat3dgen/run.sh",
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


if __name__ == "__main__":
    main()
