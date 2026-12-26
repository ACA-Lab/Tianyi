"""Run the paired ShapeR lemon evaluation with a shared first noise tensor."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Draw the benchmark noise on one A100."
    )
    args = parser.parse_args()
    if args.prepare:
        subprocess.run(
            [
                "scripts/run_a100.sh",
                "a100-cu124-shaper",
                "python",
                "-c",
                "import torch; torch.manual_seed(613); "
                "noise = torch.randn((1, 8192, 64), device='cuda'); "
                "torch.save(noise.cpu(), '/outputs/shaper-noise.pt')",
            ],
            cwd=ROOT,
            check=True,
        )
        return

    subprocess.run(
        [
            "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            "SHAPER_NOISE=/outputs/shaper-noise.pt python3 -B "
            "-m evaluation.shaper_geometry.evaluate --output-dir /outputs/shaper",
        ],
        env={
            **os.environ,
            "TIANYI_MUXI_PYTHONPATH": "/workspace:/opt/tianyi/shaper/deps",
        },
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
