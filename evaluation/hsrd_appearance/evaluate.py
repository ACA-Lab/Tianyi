"""Reconstruct one HSRD subject and score its nonpaired front-view appearance."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = "/outputs/inputs/front_ymax.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lhm_1b", "lhm_1b_hf"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / args.model) / "hsrd-appearance"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.hsrd_appearance._dataset",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/models" / args.model / "run.sh",
            "--image",
            FIXTURE,
            "--seed",
            "42",
            "--output",
            "/outputs/canonical.ply",
        ],
        env=env,
        check=True,
    )
    threads = (
        ["OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1"]
        if args.model == "lhm_1b"
        else []
    )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-lhm",
            "env",
            "PYTHONHASHSEED=42",
            *threads,
            "python",
            "-m",
            "evaluation.hsrd_appearance._score",
            "--ply",
            "/outputs/canonical.ply",
            "--output",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
