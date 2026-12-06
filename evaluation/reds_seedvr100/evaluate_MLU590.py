"""Evaluate SeedVR2 7B on the 100 REDS validation images."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "seedvr2_comfy_stills"


def evaluate(output):
    from evaluation.reds_seedvr100.evaluate import prepare
    from evaluation.reds_seedvr100.score import score

    prepare(output)
    subprocess.run(
        [
            sys.executable,
            "-m",
            f"tianyi.platforms.MLU_590.{MODEL}.infer",
            "--input",
            output / "input",
            "--output-dir",
            output / "restored",
        ],
        check=True,
    )
    os.environ["PATH"] = f"/opt/tianyi/seedvr2-comfy/bin:{os.environ['PATH']}"
    score(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=[MODEL])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs") / MODEL / "reds100-mlu590"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--seedvr2-comfy",
            "-c",
            (
                "from pathlib import Path; "
                "from evaluation.reds_seedvr100.evaluate_MLU590 import evaluate; "
                'evaluate(Path("/outputs"))'
            ),
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
