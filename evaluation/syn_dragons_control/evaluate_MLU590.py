"""Evaluate Syn-dragonsMY shape accuracy and RGB error on MLU590."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["syn_dragons_my"])
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--ddpm",
            "-m",
            "evaluation.syn_dragons_control._score_MLU590",
            "--output-dir",
            f"/outputs/{args.model}/syn_dragons_control_mlu590",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
