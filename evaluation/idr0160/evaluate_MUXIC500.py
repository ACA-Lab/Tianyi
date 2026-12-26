"""Evaluate MetaX C500 DDPM Iris samples against IDR0160 screenA."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.idr0160.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ddpm_iris_256_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/ddpm_iris_256/run.sh",
                "--seed",
                "42",
                "--count",
                str(len(fixture["samples"])),
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )

    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/clean-fid:/opt/tianyi/wam"
        ":/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "--bash",
            "-c",
            "OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python3 -m evaluation.idr0160._score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
