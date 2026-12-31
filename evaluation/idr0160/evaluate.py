"""Generate the frozen 100-image sample and evaluate against IDR0160 screenA."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    directory = "ddpm_iris_256_ascend910b" if ascend else "ddpm_iris_256"
    models = "platforms/Ascend_910B" if ascend else "models"
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / directory)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi" / models / "ddpm_iris_256/run.sh",
            "--seed",
            "42",
            "--count",
            str(len(fixture["samples"])),
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    if ascend:
        command = [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "--bash",
            "-c",
            'OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 exec python "$@"',
            "bash",
        ]
    else:
        command = [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310",
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "OMP_NUM_THREADS=8",
            "OPENBLAS_NUM_THREADS=8",
            "python3",
        ]
    subprocess.run(
        [*command, "-m", "evaluation.idr0160._score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
