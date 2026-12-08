"""Evaluate CLIP4Clip retrieval on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/clip4clip/msrvtt"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'PATH=/opt/tianyi/ffmpeg44/bin:$PATH exec python3 -B "$@"',
            "python3",
            "-m",
            "evaluation.msrvtt_clip4clip.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
