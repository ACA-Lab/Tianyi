"""Evaluate LTX-2.3 DeArchive on the frozen DAVIS clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="ltx23_dearchive", choices=("ltx23_dearchive",)
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/ltx23_dearchive/davis_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_COMFY_ROOT": "/opt/ComfyUI-0.37",
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:"
            "/opt/tianyi/transformers-4.51:/opt/tianyi/clean-fid"
        ),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'PATH="/opt/tianyi/ffmpeg44/bin:$PATH" '
            'exec python3 -B -m evaluation.davis_video_restoration.score "$@"',
            "davis-video-restoration",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            "--x264-avx2",
            "24",
            "49",
            "74",
            "99",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
