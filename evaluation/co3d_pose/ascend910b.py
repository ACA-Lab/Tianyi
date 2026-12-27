"""Prepare CO3D views, predict camera poses and score them on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(model, infer_args, *, score_args=(), score_path="/opt/parquet19"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / model / "co3d-ascend910b"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_ascend910b.sh"
    benchmark = f"evaluation.co3d_{model}"
    if not args.score_only:
        subprocess.run(
            [launcher, "-m", f"{benchmark}.prepare"],
            env={**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/parquet19"},
            check=True,
        )
        subprocess.run(
            [ROOT / "tianyi/platforms/Ascend_910B" / model / "run.sh", *infer_args],
            env=env,
            check=True,
        )
    subprocess.run(
        [launcher, "-m", f"{benchmark}.score", *score_args],
        env={**env, "TIANYI_ASCEND_PYTHONPATH": score_path},
        check=True,
    )
