"""Evaluate generated avatars against CC0 Nouns on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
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
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    output = args.output_dir or ROOT / "outputs" / args.model / "nouns_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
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
    threads = 4
    if args.model == "crypto_gan":
        threads = 6
        env["TIANYI_MUXI_OMP_NUM_THREADS"] = str(threads)
    command = [ROOT / "scripts/run_muxic500.sh"]
    cpu_scored = (
        "huggingnft_cryptoadz",
        "huggingnft_nftrex",
        "huggingnft_trippytoadznft",
    )
    device = "cpu" if args.model in cpu_scored else "cuda"
    if device == "cpu":
        command.append("--cpu")
    command.extend(
        [
            "--bash",
            "-c",
            f"exec env OPENBLAS_NUM_THREADS={threads} MKL_NUM_THREADS={threads} "
            'python3 -m evaluation.nouns._score "$@"',
            "nouns-score",
            str(config["feature_raster"]),
            "--device",
            device,
            "--batch-size",
            str(config.get("score_batch_size", 64)),
        ]
    )
    if args.model in ("huggingnft_boredapeyachtclub", "huggingnft_etherbears"):
        command.extend(["--kid-device", "cpu"])
    subprocess.run(
        command,
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
