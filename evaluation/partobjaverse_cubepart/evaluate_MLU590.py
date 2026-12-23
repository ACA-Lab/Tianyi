"""Generate and score the frozen PartObjaverse-Tiny reconstruction."""

import argparse
import os
import subprocess
from pathlib import Path

from fixture import PARTS, UID

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["cubepart"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/cubepart-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    run = [ROOT / "scripts/run_mlu590.sh", "--cubepart", "-m"]
    subprocess.run(
        [*run, "evaluation.partobjaverse_cubepart.fixture"], env=env, check=True
    )
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/cubepart/run.sh",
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
        [*run, "evaluation.partobjaverse_cubepart.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
