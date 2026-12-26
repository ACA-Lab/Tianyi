"""Generate Keras DDIM images and score the fixed iNaturalist flower set."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("keras_ddim_flowers",))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/keras_ddim_flowers/clean-fid")
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    model = ROOT / "tianyi/platforms/MLU_590/keras_ddim_flowers/run.sh"
    runtime = ROOT / "scripts/run_mlu590.sh"
    for command in (
        [runtime, "--keras-lowlight", "-m", "evaluation.inaturalist_flowers._prepare"],
        [model, "--seed", "42", "--count", "100", "--output-dir", "/outputs/generated"],
        [runtime, "--clean-fid-cpu", "-m", "evaluation.inaturalist_flowers._score"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
