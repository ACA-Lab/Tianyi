"""Reconstruct the fixed GSO tableware sample and measure vertex distance."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.gso_reference_mesh import fetch_reference
from evaluation.meshanything_gso.evaluate import REFERENCE_SHA256, REFERENCE_URL

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["meshanything"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/meshanything/gso-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fetch_reference(args.output_dir / "reference.obj", REFERENCE_URL, REFERENCE_SHA256)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_mlu590.sh"
    score = [
        launcher,
        "--meshanything",
        "-m",
        "evaluation.meshanything_gso.score",
    ]
    if not args.score_only:
        subprocess.run([*score, "prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/meshanything/run.sh",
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
