"""Evaluate Wan2.1 VAE reconstruction on ten Pexels clips on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("lightx2v_wan21_vae",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or Path("outputs") / args.model / "pexels-reconstruction-mlu590"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--comfy-ltx",
            "-m",
            "evaluation.pexels_reconstruction._score_MLU590",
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
