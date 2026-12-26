"""Evaluate the FT-MSE VAE on all 100 DIV2K validation images."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["sd_vae_ft_mse"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-ascend910b"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            (
                "from evaluation.div2k_vae.score import main; "
                "main(model_package='tianyi.platforms.Ascend_910B')"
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
