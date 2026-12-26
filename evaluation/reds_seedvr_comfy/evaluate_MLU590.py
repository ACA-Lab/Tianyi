"""Evaluate SeedVR2 video upscaling on the 100-frame REDS validation sequence."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("seedvr2_comfy",), required=True)
    parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--seedvr2-comfy-video",
            "-c",
            "from evaluation.reds_seedvr_comfy.evaluate import main; "
            "from tianyi.platforms.MLU_590.seedvr2_comfy.infer import upscale_video; "
            "main(upscale_video)",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
