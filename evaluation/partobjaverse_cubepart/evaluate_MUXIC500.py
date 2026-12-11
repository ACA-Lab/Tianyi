"""Generate and score the frozen PartObjaverse-Tiny reconstruction on C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.partobjaverse_cubepart.evaluate import ROOT
from evaluation.partobjaverse_cubepart.fixture import PARTS, UID

RUN = ROOT / "scripts/run_muxic500.sh"
MODEL = ROOT / "tianyi/platforms/MUXI_C500/cubepart"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/cubepart_eval")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/cubepart/deps",
    }
    cpu = [RUN, "--cpu", "-m"]
    subprocess.run(
        [*cpu, "evaluation.partobjaverse_cubepart.fixture"], env=env, check=True
    )
    if not args.score_only:
        noise = output / "a100-initial-noise.pt"
        if not noise.is_file():
            parser.error(f"Capture the A100 initial noise at {noise} before evaluating")
        subprocess.run(
            [
                MODEL / "run.sh",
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
            env={**env, "TIANYI_CUBEPART_INITIAL_NOISE": "/outputs/" + noise.name},
            check=True,
        )
    subprocess.run(
        [*cpu, "evaluation.partobjaverse_cubepart.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
