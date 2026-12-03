"""Evaluate ImageNet VQGAN reconstruction quality and paired KID."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenet_vq_reconstruction"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            config["inference_profile"],
            "python",
            "-m",
            "evaluation.imagenet_vq_reconstruction.generate",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launcher,
            "a100-cu124-portrait-sr",
            "python",
            "-m",
            "evaluation.imagenet_vq_reconstruction.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
