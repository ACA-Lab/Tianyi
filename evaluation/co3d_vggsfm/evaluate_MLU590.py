"""Evaluate VGGSfM relative poses on CO3D using MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["vggsfm"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs/vggsfm/co3d").resolve()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vggsfm",
            "-m",
            "evaluation.co3d_vggsfm.benchmark_MLU590",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
