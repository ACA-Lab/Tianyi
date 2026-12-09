"""Score CLEAR subtitle removal on 15 DAVIS validation clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/clear_cogvideox/davis-muxic500",
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/clear-cogvideox:/opt/tianyi/sdxl-lora-legacy:/opt/tianyi/vace-preview"
        ),
        "PYTORCH_ENABLE_SAME_RAND_A100": "1",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-c",
            "from evaluation.davis_subtitle_removal.score import main; "
            "main(encoder_args=('-threads:v', '15', '-x264-params', 'asm=avx2'))",
            "--model",
            "clear_cogvideox",
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
