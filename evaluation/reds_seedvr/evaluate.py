"""Run both SeedVR2 7B checkpoints on the entire REDS sequence and score each one."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/seedvr2_7b/reds"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    for variant in ("standard", "sharp"):
        subprocess.run(
            [
                launcher,
                "a100-cu124-seedvr2-7b",
                "python",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=1",
                "-m",
                "evaluation.reds_seedvr.generate",
                "--variant",
                variant,
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            launcher,
            "a100-cu124-portrait-sr",
            "python",
            "-m",
            "evaluation.reds_seedvr.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
