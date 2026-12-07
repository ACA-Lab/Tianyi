"""Evaluate SLAM3R point maps on 7-Scenes Chess on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEQUENCES = {"slam3r_i2p": "seq-03", "slam3r_l2w": "seq-01"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=SEQUENCES)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "seven_scenes_points"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.seven_scenes_points.score",
            "--model",
            args.model,
            "--sequence",
            SEQUENCES[args.model],
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/slam3r",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
