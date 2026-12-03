"""Generate the 100 Keras DDIM samples and score the frozen flower cohort."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs/keras_ddim_flowers/inat_flowers"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    commands = [
        [
            ROOT / "tianyi/models/keras_ddim_flowers/run.sh",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        [
            launcher,
            "a100-cu124-tensorflow217",
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "python",
            "-m",
            "evaluation.inat_flowers.prepare",
        ],
        [
            launcher,
            "a100-cu124-py310",
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
            "python",
            "-m",
            "evaluation.inat_flowers._score",
        ],
    ]
    for command in commands:
        subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
