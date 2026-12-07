"""Generate and score Lambda image variations on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT

MODEL = ROOT / "tianyi/platforms/MUXI_C500/sd_image_conditioned"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / MODEL.name / "imagenetv2_conditioned100",
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/sd-image-conditioned:/opt/tianyi/sd-image-conditioned/deps:"
            "/opt/tianyi/transformers-4.57"
        ),
    }
    launcher = ROOT / "scripts/run_muxic500.sh"
    for command in (
        [launcher, "--cpu", "-m", "evaluation.imagenetv2_image_conditioned.prepare"],
        [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"],
        [launcher, "-m", "evaluation.imagenetv2_image_conditioned.score"],
    ):
        subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
