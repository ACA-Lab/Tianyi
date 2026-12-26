"""Evaluate DAVIS video reconstruction on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATHS = {
    "wan21_vae": "/opt/ComfyUI-0.37:/opt/tianyi/comfyui-0.37:/opt/tianyi/vace-preview",
    "prunavaed": "/opt/tianyi/prunavaed:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.38:/opt/tianyi/vace-preview",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PATHS, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "davis_video_vae_muxic500"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'PATH=/opt/tianyi/ffmpeg44/bin:$PATH exec python3 -B "$@"',
            "python3",
            "-m",
            "evaluation.davis_video_vae.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": MODEL_PATHS[args.model],
        },
        check=True,
    )


if __name__ == "__main__":
    main()
