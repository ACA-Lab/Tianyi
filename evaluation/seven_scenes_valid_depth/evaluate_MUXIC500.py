"""Evaluate Align3R Depth Pro point maps on 7-Scenes Chess on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("align3r_depthpro",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir
        or ROOT / "outputs" / args.model / "seven_scenes_valid_depth_muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.seven_scenes_valid_depth.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_OMP_NUM_THREADS": "6",
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/align3r:/opt/tianyi/align3r/third_party/ml-depth-pro/src:"
                "/opt/tianyi/align3r/deps"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
