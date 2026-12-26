"""Run and score the VOID lime example on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.void_lime.evaluate import prepare

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/void/lime-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/void_video_edit/run.sh",
                "--input-dir",
                "/outputs/lime",
                "--output-dir",
                "/outputs/result",
                "--seed",
                "42",
                "--save-tensor",
            ],
            check=True,
            env=env,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/void:/opt/tianyi/void/deps:/opt/tianyi/diffusers-0.35:"
        "/opt/tianyi/transformers-4.57:/opt/tianyi/vace-preview:/opt/tianyi/gigatime/deps:"
        "/opt/tianyi/da3:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/hairfastgan/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.void_lime.evaluate",
            "score",
            "--work-dir",
            "/outputs",
            "--tensor",
            "/outputs/result/frames.pt",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
