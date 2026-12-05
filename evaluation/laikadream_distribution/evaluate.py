"""Generate and score the original LaikaDream distribution evaluation."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from evaluation.zip_members import file_hash

ROOT = Path(__file__).resolve().parents[2]
CROP_SHA256 = "e132ffd01bf405602122493ab3d99104de965c877a8450ca79b7853067559346"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-crop", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/laikadream_v1"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if file_hash(args.archived_crop) != CROP_SHA256:
        raise ValueError("--archived-crop must be the original 002.png")
    crop = output / "002.png"
    if args.archived_crop.resolve() != crop:
        shutil.copyfile(args.archived_crop, crop)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models/laikadream_v1/run.sh",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-eval-cpu",
            "env",
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=4",
            "/opt/vbench/bin/python",
            "-m",
            "evaluation.laikadream_distribution.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
