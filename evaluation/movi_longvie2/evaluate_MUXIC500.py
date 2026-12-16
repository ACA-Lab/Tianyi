"""Reconstruct the 15 MOVi-A scenes with LongVie2 on one MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.movi_longvie2.evaluate import ROOT

RUN = ROOT / "scripts/run_muxic500.sh"
PYTHON = [
    "--bash",
    "-c",
    'PATH=/opt/tianyi/ffmpeg44/bin:$PATH exec python3 -B -m "$@"',
    "python3",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/longvie2_muxic500/movi_a"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = dict(os.environ, TIANYI_OUTPUT_DIR=str(args.output_dir.resolve()))
    if not args.score_only:
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/longvie2/utils:/opt/tianyi/longvie2/deps:"
            "/opt/tianyi/benchmark-data"
        )
        subprocess.run(
            [RUN, *PYTHON, "evaluation.movi_longvie2.prepare", "--output", "/outputs"],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/longvie2/run.sh",
                "--requests",
                "/outputs/requests.json",
                "--steps",
                "20",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/clean-fid"
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "2"
    subprocess.run(
        [
            RUN,
            "--cpu",
            *PYTHON,
            "evaluation.movi_longvie2.score",
            "--references",
            "/outputs/inputs",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/scoring",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
