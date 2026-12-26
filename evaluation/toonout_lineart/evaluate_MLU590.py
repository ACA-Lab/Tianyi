"""Evaluate anime lineart conditioning on ToonOut on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("controlnet_sd15_lineart_anime_toonout25",)
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "toonout-lineart-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--controlnet-anime-lineart",
        "-m",
        "evaluation.toonout_lineart._benchmark_MLU590",
    ]
    subprocess.run([*benchmark, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
