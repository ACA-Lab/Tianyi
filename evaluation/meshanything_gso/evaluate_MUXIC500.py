"""Reconstruct the fixed GSO tableware sample and measure vertex distance."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.gso_reference_mesh import fetch_reference
from evaluation.meshanything_gso.evaluate import REFERENCE_SHA256, REFERENCE_URL

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/meshanything_gso_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fetch_reference(output / "reference.obj", REFERENCE_URL, REFERENCE_SHA256)
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/meshanything:/opt/tianyi/meshanything/deps:/opt/tianyi/gigatime/deps",
    }
    score = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.meshanything_gso.score",
    ]
    if not args.score_only:
        subprocess.run([*score, "prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/meshanything/run.sh",
                "--input",
                "/outputs/points.npy",
                "--output",
                "/outputs/generated.obj",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*score, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
