"""Evaluate MASt3R relative poses on 40 CO3D image pairs."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/mast3r/co3d-ascend910b"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/parquet19",
    }
    benchmark = [
        "bash",
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.mast3r_co3d.evaluate",
        "--output-dir",
        "/outputs",
        "--stage",
    ]
    subprocess.run([*benchmark, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B/mast3r/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
            "--output",
            "/outputs/poses.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
