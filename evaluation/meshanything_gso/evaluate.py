"""Reconstruct the fixed GSO tableware sample and measure vertex distance."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.gso_reference_mesh import fetch_reference

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_URL = (
    "https://fuel.gazebosim.org/1.0/GoogleResearch/models/"
    "TABLEWARE_SET/1/files/meshes/model.obj"
)
REFERENCE_SHA256 = "a6726cac3771011522f5a4336319d3b5d7192fd108024713fd3a10f050c0f5ed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/meshanything_gso")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fetch_reference(args.output_dir / "reference.obj", REFERENCE_URL, REFERENCE_SHA256)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_a100.sh"
    score = [
        launcher,
        "a100-cu124-meshanything-cpu",
        "python",
        "-m",
        "evaluation.meshanything_gso.score",
    ]
    if not args.score_only:
        subprocess.run([*score, "prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/models/meshanything/run.sh",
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
