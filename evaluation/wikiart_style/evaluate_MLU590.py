"""Generate and score 100 Projected GAN paintings against WikiArt."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=["projected_gan_abstract_expressionism", "projected_gan_popart"],
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "wikiart_style_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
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
            ROOT / "scripts/run_mlu590.sh",
            "--projected-gan",
            "-m",
            "evaluation.wikiart_style._score_MLU590",
            Path("tianyi/models") / args.model / "config.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
