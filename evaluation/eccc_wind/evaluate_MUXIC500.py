"""Evaluate Granite WxC on the first 100 ECCC test pairs with one MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.eccc_wind.evaluate import COUNT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["granite_wxc"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "eccc_wind_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/granite-wxc:/opt/tianyi/granite-wxc/deps",
    }
    launcher = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [
            launcher,
            *(["--cpu"] if args.score_only else []),
            "-m",
            "evaluation.eccc_wind.worker",
            "--start",
            "0",
            "--count",
            str(COUNT),
            "--output-dir",
            "/outputs/generated",
            *(["--score-only"] if args.score_only else []),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.eccc_wind.score",
            "--scores",
            "/outputs/generated/scores",
            "--output",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
