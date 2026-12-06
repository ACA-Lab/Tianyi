"""Evaluate LivePortrait on the authors' 148-frame example using MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import prepare

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("liveportrait",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/liveportrait"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/liveportrait/run.sh",
            "--source",
            "/outputs/s9.jpg",
            "--driving",
            "/outputs/d5.pkl",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--liveportrait",
            "-m",
            "evaluation.liveportrait.evaluate",
            "score",
            "--work-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
