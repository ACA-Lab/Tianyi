"""Evaluate AnySplat camera poses on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/co3d_anysplat")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [launcher, "--cpu", "-m", "evaluation.co3d_anysplat.prepare"],
            env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/benchmark-data"},
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/anysplat/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/anysplat:/opt/tianyi/anysplat/deps:/opt/tianyi/mvsplat/deps:"
        "/opt/tianyi/apple-sharp/deps"
    )
    subprocess.run(
        [launcher, "--cpu", "-m", "evaluation.co3d_anysplat.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
