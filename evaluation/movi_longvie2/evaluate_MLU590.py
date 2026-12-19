"""Reconstruct the 15 MOVi-A scenes with LongVie2 on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["longvie2"])
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/longvie2/movi_a_mlu590"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reuse-inputs",
        action="store_true",
        help="Use inputs/ and requests.json prepared for the A100 run.",
    )
    mode.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        if not args.reuse_inputs:
            subprocess.run(
                [
                    RUN,
                    "--longvie2",
                    "-m",
                    "evaluation.movi_longvie2.prepare",
                    "--output",
                    "/outputs",
                    "--device",
                    "mlu",
                ],
                check=True,
                env=env,
            )
        model = ROOT / "tianyi/platforms/MLU_590" / args.model
        subprocess.run(
            [model / "run.sh", "--requests", "/outputs/requests.json", "--steps", "20"],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            RUN,
            "--longvie2-score",
            "-m",
            "evaluation.movi_longvie2.score",
            "--references",
            "/outputs/inputs",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/scoring",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
