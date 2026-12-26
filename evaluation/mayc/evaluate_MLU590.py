"""Generate Bored Apes samples and run the MAYC distribution score on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "ddpm_bored_apes_128"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "mayc-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            launcher,
            "--seed",
            "42",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--mayc",
            "-c",
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.mayc._score import main; set_precision(); main('mlu:0')",
            f"tianyi/models/{args.model}/config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
