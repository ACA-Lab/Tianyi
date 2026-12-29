"""Run VOID pass 1 on Ascend 910B and score the unpadded lime frames."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.void_lime.evaluate import prepare

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "tianyi/platforms/Ascend_910B/void_video_edit/run.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/void/lime-ascend910b"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                RUN,
                "--input-dir",
                "/outputs/lime",
                "--output-dir",
                "/outputs/result",
                "--seed",
                "42",
                "--save-tensor",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            RUN,
            "--evaluate",
            "--work-dir",
            "/outputs",
            "--tensor",
            "/outputs/result/frames.pt",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
