"""Evaluate HunyuanPortrait identity similarity on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/hunyuan_portrait_identity_muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/hunyuanportrait:/opt/tianyi/hunyuanportrait/deps",
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if args.score_only else []),
            "-m",
            "evaluation.hunyuan_portrait_identity.evaluate",
            "--work-dir",
            "/outputs",
            *(["--score-only"] if args.score_only else []),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
