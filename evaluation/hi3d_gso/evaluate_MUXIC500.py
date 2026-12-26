"""Evaluate the five Hi3D GSO orbit views on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/hi3d/gso_muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'U2NET_HOME=/hf/u2net exec python3 -B "$@"',
            "python3",
            "-m",
            "evaluation.hi3d_gso.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:"
                "/opt/tianyi/av-17.1:/opt/tianyi/hi3d:/opt/tianyi/hi3d/deps:"
                "/opt/tianyi/hairfastgan/openai-clip:/opt/tianyi/modelscope142:"
                "/opt/tianyi/hairfastgan/deps:/opt/tianyi/vace-preview:/opt/tianyi/comfyui-0.37"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
