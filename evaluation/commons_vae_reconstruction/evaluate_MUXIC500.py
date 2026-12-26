"""Evaluate SD VAE FT-EMA on the Commons portrait crops on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/sd_vae_ft_ema")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.commons_vae_reconstruction.score",
            "--model",
            "sd_vae_ft_ema",
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/diffusers-0.35:/opt/tianyi/clean-fid:/opt/tianyi/wam:"
                "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
            ),
        },
    )


if __name__ == "__main__":
    main()
