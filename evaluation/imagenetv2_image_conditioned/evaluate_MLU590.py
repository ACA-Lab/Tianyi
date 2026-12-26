"""Evaluate Stable Diffusion Image Conditioned on MLU590."""

import argparse
import os
import subprocess
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("sd_image_conditioned",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "imagenetv2-mlu590"
    model = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    runtime = (ROOT / "scripts/run_mlu590.sh", "--sd-image-conditioned")
    run = partial(
        subprocess.run,
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
    )
    run([*runtime, "-m", "evaluation.imagenetv2_image_conditioned.prepare"])
    run([model, "--requests", "/outputs/requests.jsonl"])
    run(
        [
            *runtime,
            "-c",
            "from pathlib import Path; "
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.imagenetv2_image_conditioned.score import score; "
            "set_precision(); score(Path('/outputs'), device='mlu:0')",
        ]
    )


if __name__ == "__main__":
    main()
