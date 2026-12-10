"""Evaluate the LightX2V Wan2.1 VAE on the Pexels clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lightx2v_wan21_vae"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/lightx2v_wan21_vae")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.pexels_reconstruction.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/ComfyUI-0.37:/opt/tianyi/comfyui-0.37:"
                "/opt/tianyi/comfyui:/opt/tianyi/da3"
            ),
        },
    )


if __name__ == "__main__":
    main()
