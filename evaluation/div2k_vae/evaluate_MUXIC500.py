"""Evaluate a diffusion autoencoder on the 100 DIV2K crops using MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIFFUSERS = {
    "sd_vae_ft_mse": "diffusers-0.37",
    "sdxl_vae_fp16_fix": "diffusers-0.35",
    "sdxl_vae": "diffusers-0.37",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=DIFFUSERS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-vae-muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": f"/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/{DIFFUSERS[args.model]}:/opt/tianyi/wam",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.div2k_vae.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
