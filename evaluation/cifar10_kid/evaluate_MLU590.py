"""Evaluate R3GAN's CIFAR-10 airplane class on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("r3gan_cifar10",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = Path("tianyi/platforms/MLU_590") / args.model
    config = model / "config.json"
    protocol = json.loads((ROOT / config).read_text())["evaluation"]
    output = args.output_dir or Path("outputs") / args.model / "cifar10_kid_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / model / "run.sh",
            "--seed",
            "42",
            "--count",
            str(protocol["generated_count"]),
            "--class-index",
            str(protocol["class_index"]),
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid",
            "-m",
            "evaluation.clean_fid._score_MLU590",
            config,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
