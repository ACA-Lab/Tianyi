"""Evaluate the ImageDream Diffusers port on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.imagedream_sdxl.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/multi_view_diffusion/imagedream_sdxl",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/multi_view_diffusion/run.sh",
                "--requests",
                "/outputs/requests.json",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.imagedream_sdxl.score",
            "--device",
            "cpu",
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.53:/opt/tianyi/qwen-edit-sdpa",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
