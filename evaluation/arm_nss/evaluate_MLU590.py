"""Run the official 100-frame Arm NSS evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("arm_nss",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/arm_nss/test"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--arm-nss",
            "-m",
            "evaluation.arm_nss.score_MLU590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
