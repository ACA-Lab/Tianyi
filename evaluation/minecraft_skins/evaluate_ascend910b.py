"""Generate 100 Mineskin textures on one 910B and compute FID and KID on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ascend910b import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("mineskin_diffusion",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "minecraft_skins-ascend910b"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh",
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
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.minecraft_skins._score",
            "--device",
            "cpu",
        ],
        env={**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/fid:/opt/sd15"},
        check=True,
    )


if __name__ == "__main__":
    main()
