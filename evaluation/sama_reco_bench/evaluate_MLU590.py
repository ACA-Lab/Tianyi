"""Edit 20 ReCo-Bench clips on MLU590 and measure frame-to-text alignment."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["sama_14b"])
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sama_reco_bench-mlu590"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_mlu590.sh"
    for command in (
        [launcher, "--sama-score", "-m", "evaluation.sama_reco_bench.prepare"],
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        [
            launcher,
            "--sama-score",
            "-m",
            "evaluation.sama_reco_bench.score",
            "--device",
            "cpu",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
