"""Evaluate Stable Velocity on the balanced 10,000-image ImageNetV2 split."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COUNT = 10_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("stable_velocity",))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stable_velocity/imagenetv2-mlu590"),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
        subprocess.run(
            [launcher, "--count", str(COUNT), "--output-dir", "/outputs/generated"],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pool3-fid",
            "-m",
            "evaluation.stable_velocity_imagenetv2._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
