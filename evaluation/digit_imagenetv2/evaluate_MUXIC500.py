"""Evaluate MetaX C500 DiGIT on the class-balanced ImageNetV2 split."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.digit_imagenetv2.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/digit_imagenetv2_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/digit/run.sh",
                "--input-dir",
                "/outputs/input",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )

    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.digit_imagenetv2.score",
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
