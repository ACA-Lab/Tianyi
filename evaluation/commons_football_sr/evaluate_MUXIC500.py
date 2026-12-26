"""Evaluate MetaX C500 ASASR on the 42 Commons football portraits."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/asasr_muxic500"
    )
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/asasr:/opt/tianyi/transformers-4.51"
        ":/opt/tianyi/diffusers-0.36:/opt/tianyi/lcm-sdxl:/opt/tianyi/clean-fid"
        ":/opt/tianyi/ati:/opt/tianyi/hairfastgan/deps:/opt/tianyi/michelangelo/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.commons_football_sr.score",
            "--model",
            "asasr",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
