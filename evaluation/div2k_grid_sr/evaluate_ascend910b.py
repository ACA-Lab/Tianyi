"""Reconstruct and score the 900 DIV2K grid patches on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["qai_realesrgan_x4plus"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-grid-ascend910b"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    subprocess.run(
        [
            *launcher,
            "evaluation.div2k_grid_sr.generate",
            "--platform",
            "ascend910b",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run([*launcher, "evaluation.div2k_grid_sr.score"], env=env, check=True)


if __name__ == "__main__":
    main()
