"""Evaluate the class-balanced ImageNet subset on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("lightningdit_xl_64ep",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = ROOT / "tianyi/models" / args.model / "config.json"
    count = json.loads(config.read_text())["evaluation"]["generated_count"]
    output = args.output_dir or ROOT / "outputs" / args.model / "imagenet1000_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run(
        [
            launcher,
            "--seed",
            "42",
            "--count",
            str(count),
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/benchmark-data:/opt/tianyi/wam"
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.imagenet1000._score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
