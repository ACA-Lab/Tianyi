"""Generate and score the full Serega distribution evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/serega_distribution")
    )
    parser.add_argument("--checkpoint", help="Checkpoint path inside the container")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models/serega_image_1_mini/run.sh",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
                *(["--checkpoint", args.checkpoint] if args.checkpoint else []),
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
            "evaluation.serega_distribution.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
