"""Evaluate Black Magic on five underexposed DAVIS clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx23_black_magic"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "davis_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_COMFY_ROOT": "/opt/ComfyUI-0.37",
        "TIANYI_MUXI_PYTHONPATH": (
            "/workspace:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui"
        ),
        "TIANYI_MUXI_OMP_NUM_THREADS": "4",
        "TIANYI_MUXI_SHM_SIZE": "20g",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'PATH="/opt/tianyi/ffmpeg44/bin:$PATH" '
            'exec python3 -B -m evaluation.davis_underexposure._score_MUXIC500 "$@"',
            "davis-underexposure",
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
