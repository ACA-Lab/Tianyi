"""Generate and score one sample in each of 100 ImageNet classes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenet_class_fid"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    labels = [str(n) for n in range(0, 1000, 10)]
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            ROOT / "tianyi/models" / args.model / "run.sh",
            "--class-labels",
            *labels,
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            launcher,
            "a100-cu124-parquet19",
            "python",
            "-m",
            "evaluation.imagenet_class_fid.reference",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            launcher,
            "a100-cu117-eval",
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
            "/opt/vbench/bin/python",
            "-m",
            "evaluation.imagenet_class_fid.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
