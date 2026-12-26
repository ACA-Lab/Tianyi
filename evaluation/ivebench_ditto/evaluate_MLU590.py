"""Run the three-clip IVEBench Short diagnostic for Ditto."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["ditto"])
    parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--ditto",
            "-m",
            "evaluation.ivebench_ditto.diagnostic",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
