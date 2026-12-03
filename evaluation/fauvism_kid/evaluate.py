"""Generate 100 FastGAN samples and score them against 11 Fauvist still lifes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/fastgan_fauvism"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / MODEL.name)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                MODEL / "run.sh",
                "--count",
                "100",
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
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.fauvism_kid.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
