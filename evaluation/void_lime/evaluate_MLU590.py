"""Evaluate Netflix VOID pass 1 on the author's lime clip with MLU590."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["void_video_edit"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or Path("outputs") / args.model) / "void-lime-mlu590"
    subprocess.run(
        [
            sys.executable,
            Path(__file__).with_name("evaluate.py"),
            "prepare",
            "--work-dir",
            output,
        ],
        check=True,
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            launcher,
            "--input-dir",
            "/outputs/lime",
            "--output-dir",
            "/outputs/result",
            "--save-tensor",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--void",
            "-m",
            "evaluation.void_lime.evaluate",
            "score",
            "--work-dir",
            "/outputs",
            "--tensor",
            "/outputs/result/frames.pt",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
