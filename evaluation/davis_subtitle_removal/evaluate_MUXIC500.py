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
    parser.add_argument(
        "--input-dir", type=Path, help="A100 directory with the 15 subtitled MP4s"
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
    command = [
        ROOT / "scripts/run_muxic500.sh",
        "-m",
        "evaluation.davis_subtitle_removal.score",
        "--model",
        "clear_cogvideox",
        "--output-dir",
        "/outputs",
    ]
    if args.input_dir is not None:
        env["TIANYI_ASSET_DIR"] = str(args.input_dir.resolve(strict=True))
        command.extend(["--input-dir", "/assets"])
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
