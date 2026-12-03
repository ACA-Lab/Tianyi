"""Run the official 100-frame NSS benchmark on one A100."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/arm_nss/test"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-arm-nss",
            "python",
            "-m",
            "evaluation.arm_nss.score",
        ],
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
    )


if __name__ == "__main__":
    main()
