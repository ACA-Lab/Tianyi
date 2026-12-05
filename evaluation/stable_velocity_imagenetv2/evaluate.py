"""Generate the balanced ImageNetV2-10k split and run its FID and KID evaluation."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.a100_shards import run_shards

ROOT = Path(__file__).resolve().parents[2]
COUNT = 10000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/stable_velocity_imagenetv2")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        run_shards(ROOT / "tianyi/models/stable_velocity/run.sh", env, COUNT)
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-stable-velocity",
            "python",
            "-m",
            "evaluation.stable_velocity_imagenetv2.score",
        ],
        env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
