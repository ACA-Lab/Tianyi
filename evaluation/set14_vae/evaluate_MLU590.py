"""Evaluate Furception VAE on the Set14 HR center crops with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["furception_vae"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "set14-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--set14-vae",
            "-c",
            (
                "from evaluation.set14_vae.score import main; "
                "main(model_package='tianyi.platforms.MLU_590')"
            ),
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
