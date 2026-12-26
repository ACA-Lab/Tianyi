"""Evaluate generated avatars against the frozen CC0 Nouns collection."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "crypto_gan",
            "huggingnft_alpacadabraz",
            "huggingnft_azuki",
            "huggingnft_boredapeyachtclub",
            "huggingnft_cryptoadz",
            "huggingnft_cryptopunks",
            "huggingnft_cryptoskulls",
            "huggingnft_cyberkongz",
            "huggingnft_dooggies",
            "huggingnft_etherbears",
            "huggingnft_hapeprime",
            "huggingnft_mini_mutants",
            "huggingnft_nftrex",
            "huggingnft_theshiboshis",
            "huggingnft_trippytoadznft",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "nouns-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    config = ROOT / "tianyi/models" / args.model / "config.json"
    size = json.loads(config.read_text())["feature_raster"]
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--count",
            "10000",
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--huggingnft",
            "-m",
            "evaluation.nouns._score_MLU590",
            str(size),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
