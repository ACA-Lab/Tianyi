"""Evaluate NVComposer on RealEstate10K on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("nvcomposer",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "nvcomposer_re10k"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.nvcomposer_re10k.evaluate",
            "--platform",
            "ascend910b",
            "--output-dir",
            "/outputs",
            *(["--score-only"] if args.score_only else []),
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/nvcomposer:/opt/comfy",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
