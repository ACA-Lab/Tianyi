"""Evaluate C500 Pokémon DDPM outputs against the frozen Gen IX sprite set."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("pokemon_ddpm_32", "pokemon_ddpm_64"),
        default="pokemon_ddpm_32",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
            "--count",
            "100",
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
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.pokemon_genix._score",
            f"tianyi/models/{args.model}/config.json",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
