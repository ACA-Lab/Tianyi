"""Run full ImageNet VA-VAE reconstruction and scoring on one A100."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/imagenet_vavae")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-lightningdit",
            "python",
            "-m",
            "evaluation.imagenet_vavae.generate",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launcher,
            "a100-cu117-eval",
            "/opt/vbench/bin/python",
            "-c",
            "from evaluation.imagenet_vavae.score import main; main(device='cpu')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
