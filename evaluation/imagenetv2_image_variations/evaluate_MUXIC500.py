"""Generate and score Lambda PNDM image variations on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT

MODEL = ROOT / "tianyi/platforms/MUXI_C500/sd_image_variations"


def evaluate(output, model, package, pythonpath):
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": pythonpath,
    }
    launcher = ROOT / "scripts/run_muxic500.sh"
    for command in (
        [launcher, "--cpu", "-m", f"{package}.prepare"],
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"],
        [launcher, "-m", f"{package}.score"],
    ):
        subprocess.run(command, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / MODEL.name / "imagenetv2_variations100",
    )
    evaluate(
        parser.parse_args().output_dir,
        MODEL,
        "evaluation.imagenetv2_image_variations",
        "/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57",
    )


if __name__ == "__main__":
    main()
