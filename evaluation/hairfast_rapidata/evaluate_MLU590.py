"""Evaluate HairFastGAN on the 50 frozen Rapidata photo triples on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["hairfastgan"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or Path("outputs") / args.model
    ) / "hairfast-rapidata50-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    container = ROOT / "scripts/run_mlu590.sh"
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            container,
            "--hairfastgan-data",
            "-m",
            "evaluation.hairfast_rapidata._benchmark",
            "50",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            container,
            "--hairfastgan-score",
            "-m",
            "evaluation.hairfast_rapidata._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
