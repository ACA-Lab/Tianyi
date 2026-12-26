"""Evaluate the same 100 ImageNetV2 classes with IMM on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/imm_imagenetv2")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_OUTPUT_DIR"] = str(args.output_dir.resolve())
    env["TIANYI_MUXI_PYTHONPATH"] = ":".join(
        (
            "/opt/tianyi/imm",
            "/opt/tianyi/diffusers-0.36",
            "/opt/tianyi/facm/deps",
            "/opt/tianyi/qwen-edit-sdpa",
            "/opt/tianyi/clean-fid",
        )
    )
    command = [
        ROOT / "scripts/run_muxic500.sh",
        "-m",
        "evaluation.imm_imagenetv2.evaluate",
        "--output-dir",
        "/outputs",
    ]
    if args.score_only:
        command.append("--score-only")
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
