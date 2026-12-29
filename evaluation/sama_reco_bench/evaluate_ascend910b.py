"""Edit 20 ReCo-Bench clips on Ascend 910B and score frame-text alignment."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.sama_reco_bench.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sama_reco_bench-ascend910b"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/sama:/opt/peft017:/opt/comfy:/opt/pixart",
    }
    launcher = ROOT / "scripts/run_ascend910b.sh"
    for command in (
        [
            launcher,
            "-m",
            "evaluation.sama_reco_bench.evaluate",
            "--prepare-only",
            "--output-dir",
            "/outputs",
        ],
        [
            ROOT / "tianyi/platforms/Ascend_910B/sama_14b/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        [launcher, "-m", "evaluation.sama_reco_bench.score", "--device", "cpu"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
