"""Evaluate photo retrieval on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIMES = {
    "clip_vision_h": "--inat-retrieval",
    "dinov2_large": "--dino-features",
    "vgg19_block5": "--vgg19",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=RUNTIMES)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "inat_retrieval_mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            RUNTIMES[args.model],
            "-m",
            "evaluation.inaturalist_images.score",
            "--model",
            args.model,
            "--model-package",
            "tianyi.platforms.MLU_590",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
