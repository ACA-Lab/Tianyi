"""Compare the MLU590 FastGAN samples with the frozen NASA observations."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("fastgan_universe",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    config = Path("tianyi/models") / args.model / "config.json"
    output = args.output_dir or Path("outputs") / args.model / "nasa_universe_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            model / "run.sh",
            "--count",
            "100",
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-cpu",
            "-m",
            "evaluation.nasa_universe._score",
            config,
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
