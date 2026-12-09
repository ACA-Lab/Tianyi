"""Evaluate the LHM-1B-HF reconstruction on the HSRD appearance pair."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"
RUNNER = ROOT / "tianyi/platforms/MLU_590/lhm_1b_hf/run.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lhm_1b_hf",), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/lhm_1b_hf/hsrd-appearance-mlu590"),
    )
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [CONTAINER, "-m", "evaluation.hsrd_appearance._dataset"], env=env, check=True
    )
    subprocess.run(
        [
            RUNNER,
            "--image",
            "/outputs/inputs/front_ymax.png",
            "--output",
            "/outputs/canonical.ply",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [CONTAINER, "--lhm", "-m", "evaluation.hsrd_appearance.score_MLU590"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
