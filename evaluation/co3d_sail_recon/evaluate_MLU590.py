"""Evaluate SAIL-Recon on MLU590 using 50 CO3D scenes."""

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
    parser.add_argument("--model", choices=("sail_recon",), required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    runtime = [ROOT / "scripts/run_mlu590.sh", "--sail-recon", "-m"]
    if not args.score_only:
        subprocess.run(
            [*runtime, "evaluation.co3d_sail_recon.prepare"], check=True, env=env
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/sail_recon/run.sh",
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
            *runtime,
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
