"""Score commaVQ next-frame likelihood on nuScenes mini validation on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/commavq_gpt2m/ascend910b"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.nuscenes_commavq.score_ascend910b",
            "--model",
            "commavq_gpt2m",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/commavq:/opt/tianyi/da3",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
