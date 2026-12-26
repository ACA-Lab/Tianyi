"""Generate and score 900 DIV2K 4× patches on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("qai_realesrgan_x4plus",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-grid-sr-muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [
            runner,
            "-m",
            "evaluation.div2k_grid_sr.generate",
            "--platform",
            "muxic500",
            "--model",
            args.model,
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.div2k_grid_sr.score"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
