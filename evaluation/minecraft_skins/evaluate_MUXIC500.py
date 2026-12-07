"""Generate and score the 100-texture Mineskin Diffusion benchmark on C500."""

import argparse
import os
import subprocess

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/mineskin_diffusion")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": os.path.abspath(args.output_dir)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/mineskin_diffusion/run.sh",
            "--seed",
            "42",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.minecraft_skins._score",
            "--device",
            "cpu",
        ],
        check=True,
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/wikiart-metrics"},
    )


if __name__ == "__main__":
    main()
