"""Evaluate VidXTend on the same MSR-VTT videos on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vidxtend"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_OUTPUT_DIR"] = str(args.output_dir.resolve())
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vidxtend/src:/opt/tianyi/vidxtend/deps:/opt/tianyi/clean-fid"
    )
    command = [
        ROOT / "scripts/run_muxic500.sh",
        "-m",
        "evaluation.msrvtt_vidxtend.evaluate",
        "--output-dir",
        "/outputs",
        "--x264-avx2",
    ]
    if args.score_only:
        command.append("--score-only")
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
