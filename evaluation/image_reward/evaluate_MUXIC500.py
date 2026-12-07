"""Measure ImageReward's official pairwise preference accuracy on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/image_reward_muxic500"
    )
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/imagereward:/opt/tianyi/transformers-4.51"
            ":/opt/tianyi/clean-fid:/opt/tianyi/wam:/opt/tianyi/lumina-next"
        ),
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.image_reward.score",
            "--model",
            "image_reward",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
