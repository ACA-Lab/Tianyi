"""Generate and score 900 DIV2K validation patches on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qai_realesrgan_x4plus",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "div2k-grid-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "scripts/run_mlu590.sh"
    subprocess.run(
        [
            launcher,
            "--qai-realesrgan",
            "-c",
            "from evaluation.div2k_grid_sr.generate import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--cpu-image-metrics", "-m", "evaluation.div2k_grid_sr.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
