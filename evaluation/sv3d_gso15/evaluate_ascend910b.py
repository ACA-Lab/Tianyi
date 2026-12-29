"""Evaluate SV3D_p on GSO-15 using Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/sv3d_gso15-ascend910b")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/wan",
    }
    evaluate = [
        "bash",
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.sv3d_gso15.evaluate",
    ]
    if not args.score_only:
        subprocess.run(
            [*evaluate, "prepare", "--work-dir", "/outputs"], env=env, check=True
        )
        subprocess.run(
            [
                "bash",
                ROOT / "tianyi/platforms/Ascend_910B/sv3d_p/run.sh",
                "--requests",
                "/outputs/requests.json",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*evaluate, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
