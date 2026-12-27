"""Generate and score Lambda PNDM image variations on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT

MODEL = ROOT / "tianyi/platforms/Ascend_910B/sd_image_variations"


def evaluate(output, model, package, pythonpath):
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": pythonpath,
    }
    launcher = ROOT / "scripts/run_ascend910b.sh"
    for command in (
        ["bash", launcher, "-m", f"{package}.prepare"],
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"],
        ["bash", launcher, "-m", f"{package}._score_ascend910b"],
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
        "/opt/sd1",
    )


if __name__ == "__main__":
    main()
