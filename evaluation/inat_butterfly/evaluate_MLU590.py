"""Generate butterfly images and score them against iNaturalist on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "volodymyr_butterfly_ddpm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "inat-butterfly-mlu590"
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
            "--inception-distribution",
            "-c",
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.inat_butterfly._score import main; "
            "set_precision(); main('mlu:0')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
