"""Evaluate CogVideoX Canny on ten REDS sequences on MLU590."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("cogvideox_canny_controlnet",), required=True
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--cogvideox-canny",
            "-c",
            "from tianyi.platforms.MLU_590.cogvideox_canny_controlnet.infer import load_pipeline; "
            "from evaluation.reds_cogvideox_canny.evaluate import main; "
            "main(load_pipeline)",
            "--output-dir",
            f"/outputs/{args.model}/reds-mlu590",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
