"""Evaluate 4× RGB super-resolution on 96 Commons portraits on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "aura_sr_v2": "--aura-sr",
    "deepfloyd_if_ii_l_v1": "--deepfloyd-if",
    "deepfloyd_if_ii_m_v1": "--deepfloyd-if",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PROFILES, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "portrait-sr-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            PROFILES[args.model],
            "-c",
            "from evaluation.portrait_sr.score import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
