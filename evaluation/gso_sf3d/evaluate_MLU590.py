"""Evaluate Stable Fast 3D on the ten-object GSO subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["stable_fast_3d"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or ROOT / "outputs/stable_fast_3d/gso_sf3d").resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--stable-fast-3d-score",
        "-m",
        "evaluation.gso_sf3d.benchmark_MLU590",
    ]
    subprocess.run([*benchmark, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--manifest",
            "/outputs/cases.json",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
