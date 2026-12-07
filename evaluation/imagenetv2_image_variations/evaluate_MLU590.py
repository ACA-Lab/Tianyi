"""Evaluate Stable Diffusion Image Variations on MLU590."""

import argparse
import os
import subprocess
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("sd_image_variations",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "imagenetv2-mlu590"
    launcher = ROOT / "scripts/run_mlu590.sh"
    model = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    runtime = (launcher, "--sd-image-variations")
    run = partial(
        subprocess.run,
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
    )
    run([*runtime, "-m", "evaluation.imagenetv2_image_variations.prepare"])
    run([model, "--requests", "/outputs/requests.jsonl"])
    run(
        [
            *runtime,
            "-c",
            "from pathlib import Path; "
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.imagenetv2_image_variations.score import score; "
            "set_precision(); score(Path('/outputs'), device='mlu:0')",
        ]
    )


if __name__ == "__main__":
    main()
