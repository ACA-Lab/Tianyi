"""Evaluate AnySplat on the four-view CO3D split."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/anysplat/co3d-ascend910b"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_ascend910b.sh"
    if not args.score_only:
        subprocess.run(
            [launcher, "-m", "evaluation.co3d_anysplat.prepare"],
            env={**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/parquet19"},
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B/anysplat/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_ASCEND_PYTHONPATH"] = (
        "/opt/tianyi/anysplat:/opt/tianyi/zipmo:/opt/tianyi/da3"
    )
    subprocess.run(
        [launcher, "-m", "evaluation.co3d_anysplat.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
