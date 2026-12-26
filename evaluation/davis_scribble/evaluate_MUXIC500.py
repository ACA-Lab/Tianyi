"""Evaluate SparseCtrl Scribble on the 15 DAVIS validation clips with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("animatediff_sparsectrl_scribble",), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "davis-muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/sdxl-lora-legacy:/opt/tianyi/ati:/opt/tianyi/vace-preview"
    )
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if args.score_only else []),
            "-m",
            "evaluation.davis_scribble.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--ffmpeg",
            "/opt/tianyi/imageio-ffmpeg-0.4.9/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2",
            *(["--score-only"] if args.score_only else []),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
