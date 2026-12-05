"""Generate and score the frozen PartObjaverse-Tiny reconstruction."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.partobjaverse_cubepart.fixture import PARTS, UID

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/cubepart_eval")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu = [ROOT / "scripts/run_a100.sh", "a100-cu124-cubepart-cpu", "python", "-m"]
    subprocess.run(
        [*cpu, "evaluation.partobjaverse_cubepart.fixture"], env=env, check=True
    )
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models/cubepart/run.sh",
                "--mesh",
                f"/outputs/dataset/{UID}.glb",
                "--parts",
                *PARTS,
                "--seed",
                "42",
                "--steps",
                "10",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [*cpu, "evaluation.partobjaverse_cubepart.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
