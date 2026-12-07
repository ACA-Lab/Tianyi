"""Evaluate PixNerd on the 100-class ImageNet validation subset on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.imagenet100.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/pixnerd_xl_p16/muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/pixnerd_xl_p16/run.sh",
                "--seed",
                "42",
                "--count",
                "100",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/wam:/opt/tianyi/clean-fid:/opt/tianyi/benchmark-data"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.imagenet100._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
