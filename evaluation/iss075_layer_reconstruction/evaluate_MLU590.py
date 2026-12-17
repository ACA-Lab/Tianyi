"""Evaluate four-layer recomposition on ten NASA ISS075 photographs."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen_image_layered_fp8"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir
        or Path("outputs/MLU_590") / args.model / "iss075_layer_reconstruction"
    )
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    command = [
        ROOT / "scripts/run_mlu590.sh",
        "--qwen-layered-fp8",
        "-m",
        "evaluation.iss075_layer_reconstruction.score_MLU590",
    ]
    # The A100 benchmark reloaded the captioner after the first photograph.
    subprocess.run([*command, "--first"], env=env, check=True)
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
