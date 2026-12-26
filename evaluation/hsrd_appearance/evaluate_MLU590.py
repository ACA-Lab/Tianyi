"""Evaluate the LHM reconstruction on the HSRD appearance pair."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"
MODELS = ROOT / "tianyi/platforms/MLU_590"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lhm_1b", "lhm_1b_hf"), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
    )
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model / "hsrd-appearance-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [CONTAINER, "-m", "evaluation.hsrd_appearance._dataset"], env=env, check=True
    )
    subprocess.run(
        [
            MODELS / args.model / "run.sh",
            "--image",
            "/outputs/inputs/front_ymax.png",
            "--output",
            "/outputs/canonical.ply",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            CONTAINER,
            "--lhm",
            "-m",
            "evaluation.hsrd_appearance.score_MLU590",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
