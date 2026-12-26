"""Evaluate SAIL-Recon relative camera pose on MetaX C500 with CO3D."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.co3d_sail_recon.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/co3d_sail_recon/c500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run(
            [*cpu, "evaluation.co3d_sail_recon.prepare"],
            check=True,
            env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/benchmark-data"},
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/sail_recon/run.sh",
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
