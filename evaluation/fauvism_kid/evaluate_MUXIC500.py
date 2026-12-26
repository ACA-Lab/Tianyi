"""Evaluate MetaX C500 FastGAN against 11 public Fauvist still lifes."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.fauvism_kid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/fastgan_fauvism_muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/fastgan_fauvism/run.sh",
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
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.fauvism_kid.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
