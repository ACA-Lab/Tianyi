"""Score commaVQ next-frame likelihood on nuScenes mini validation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/commavq_gpt2m/muxic500"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.nuscenes_commavq.score",
            "--model",
            "commavq_gpt2m",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/commavq",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
