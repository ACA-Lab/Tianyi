"""Evaluate Smart Character Swap on 50 Rapidata photo pairs with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["klein_smart_character_swap"]
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or Path("outputs") / args.model
    ) / "rapidata_swap50-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            CONTAINER,
            "--rapidata-photos",
            "-m",
            "evaluation.rapidata_swap._benchmark",
            "50",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [CONTAINER, "--imgedit-stock-451", "-m", "evaluation.imgedit._judge_MLU590"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
