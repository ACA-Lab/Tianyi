"""Evaluate Projected GAN on the frozen WikiArt style validation set."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["projected_gan_abstract_expressionism"], required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    model = args.model
    output = args.output_dir or ROOT / "outputs" / model / "wikiart_style"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / model / "run.sh",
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
            "-m",
            "evaluation.wikiart_style._score",
            Path("tianyi/models") / model / "config.json",
        ],
        check=True,
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/wikiart-metrics"},
    )


if __name__ == "__main__":
    main()
