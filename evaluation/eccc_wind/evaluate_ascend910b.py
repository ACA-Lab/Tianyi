"""Evaluate Granite WxC on the first 100 ECCC test pairs with one Ascend 910B."""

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

    output = args.output_dir or ROOT / "outputs" / args.model / "eccc_wind_ascend910b"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/granite-wxc",
    }
    launcher = ROOT / "scripts/run_ascend910b.sh"
    subprocess.run(
        [
            "bash",
            launcher,
            "-c",
            (
                "from tianyi.platforms.Ascend_910B.device import use_fp32; "
                "from evaluation.eccc_wind.worker import main; "
                "use_fp32(); main(device='npu:0')"
            ),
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
            "bash",
            launcher,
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
