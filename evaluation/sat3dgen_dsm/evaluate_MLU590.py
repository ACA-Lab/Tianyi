"""Evaluate the archived Seattle DSM sample on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["sat3dgen"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or ROOT / "outputs/sat3dgen/seattle-dsm").resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    evaluate = [
        ROOT / "scripts/run_mlu590.sh",
        "--sat3dgen-score",
        "-m",
        "evaluation.sat3dgen_dsm.benchmark",
    ]
    subprocess.run([*evaluate, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--image",
            "/outputs/satellite.png",
            "--output",
            "/outputs/prediction.npz",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluate, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
