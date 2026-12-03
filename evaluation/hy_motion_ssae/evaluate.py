"""Generate native motions, render the wooden mesh and score 324 SSAE questions."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/hy_motion_1_0/ssae"
    )
    args = parser.parse_args()
    dest = args.output_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for profile, stage in (
        ("a100-cu124-hy-motion", "generate"),
        ("a100-cu124-hy-motion-eval", "score"),
    ):
        subprocess.run(
            [
                ROOT / "scripts/run_a100.sh",
                profile,
                "python",
                "-m",
                f"evaluation.hy_motion_ssae.{stage}",
                "--output-dir",
                "/outputs",
            ],
            env={**os.environ, "TIANYI_OUTPUT_DIR": str(dest)},
            check=True,
        )


if __name__ == "__main__":
    main()
