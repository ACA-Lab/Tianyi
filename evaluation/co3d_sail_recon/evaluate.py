"""Run SAIL-Recon and score relative camera pose on 50 CO3D scenes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/co3d_sail_recon")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu = [ROOT / "scripts/run_a100.sh", "a100-cu124-parquet19-cpu", "python", "-m"]
    if not args.score_only:
        subprocess.run(
            [*cpu, "evaluation.co3d_sail_recon.prepare"], check=True, env=env
        )
        subprocess.run(
            [
                ROOT / "tianyi/models/sail_recon/run.sh",
                "--scenes",
                "/outputs/images",
                "--output",
                "/outputs/predictions",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            *cpu,
            "evaluation.co3d_sail_recon.score",
            "--predictions",
            "/outputs/predictions",
            "--ground-truth",
            "/outputs/ground_truth",
            "--output",
            "/outputs/metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
