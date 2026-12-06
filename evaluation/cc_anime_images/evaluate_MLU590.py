"""Generate and score FBAnimeGAN samples on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("fbanime_gan",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "cc_anime_images_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590/fbanime_gan/run.sh"
    subprocess.run(
        [launcher, "--count", "100", "--output-dir", "/outputs/generated"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--fbanime-gan",
            "-m",
            "evaluation.cc_anime_images._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
