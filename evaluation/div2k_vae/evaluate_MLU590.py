"""Evaluate an autoencoder on the 100 DIV2K validation crops."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtimes = {
        "sdxl_vae": "--div2k-vae",
        "sdxl_vae_fp16_fix": "--div2k-vae",
        "sd_vae_ft_mse": "--sd-vae-ft-mse",
    }
    parser.add_argument("--model", required=True, choices=runtimes)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            runtimes[args.model],
            "-c",
            (
                "from evaluation.div2k_vae.score import main;"
                " main(model_package='tianyi.platforms.MLU_590', use_dataparallel=False)"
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
