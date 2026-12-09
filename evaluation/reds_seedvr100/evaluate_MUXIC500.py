"""Evaluate SeedVR2 still-image restoration on REDS validation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/seedvr2_reds100")
    )
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_OUTPUT_DIR"] = str(args.output_dir.resolve())
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/diffusers-0.38:/opt/tianyi/seedvr2-comfy/stills:/opt/tianyi/qwen-edit-sdpa"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.reds_seedvr100.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
