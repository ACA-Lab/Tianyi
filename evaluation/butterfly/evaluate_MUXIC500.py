"""Evaluate C500 butterfly generators against the Imageomics test specimens."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "ceyda_butterfly_gan",
            "ffxxxx_butterflies_32",
            "herooooooooo_butterflies_32",
            "hongyu_butterflies_32",
            "nileshsy_butterflies_64",
            "plants_butterflies_128",
            "sd_class_butterflies_32",
            "tenperformer_butterfly_diffusion",
            "whywexist111_butterflies_32",
        ),
        default="ceyda_butterfly_gan",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "butterfly_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}

    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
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
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/hairfastgan/deps:/opt/tianyi/michelangelo/deps:/opt/tianyi/wam"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.butterfly._score",
            Path("tianyi/models") / args.model / "config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
