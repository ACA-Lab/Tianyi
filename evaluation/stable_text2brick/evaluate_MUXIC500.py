"""Evaluate BrickGPT on the 25 StableText2Brick test captions on MetaX C500."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    env = os.environ.copy()
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = ":".join(
        (
            "/opt/tianyi/brickgpt/src",
            "/opt/tianyi/transformers-4.51",
            "/opt/tianyi/lcm-sdxl",
            "/opt/tianyi/qwen-edit-sdpa",
            "/opt/tianyi/benchmark-data",
        )
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.stable_text2brick.evaluate",
            *sys.argv[1:],
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
