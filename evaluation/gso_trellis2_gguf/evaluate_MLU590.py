"""Reconstruct and score the registered GSO tableware object on MLU590."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("trellis2_gguf_q4",))
    parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--trellis2-gguf",
            "-m",
            "evaluation.gso_trellis2_gguf.evaluate",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
