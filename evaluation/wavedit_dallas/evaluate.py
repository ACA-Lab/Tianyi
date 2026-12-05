"""Evaluate WaveDiT Base against the 46 frozen Dallas wave-1 T1 volumes."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/run_a100.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/wavedit/dallas")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        subprocess.run(
            [
                LAUNCHER,
                "a100-cu124-wavedit-prepare",
                "python",
                "-m",
                "evaluation.wavedit_dallas.prepare",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/models/wavedit/run.sh",
                "--output-dir",
                "/outputs/generated",
                "--age",
                "45",
                "--num-samples",
                "100",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            LAUNCHER,
            "a100-cu124-wavedit-metric",
            "python",
            "-m",
            "evaluation.wavedit_dallas.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
