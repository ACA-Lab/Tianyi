"""Generate and score the 100 COCO-derived SAM conditions on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.coco_sam_segmentation.evaluate import MODEL, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / MODEL.name / "coco_sam100-muxic500",
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/triplanegaussian/deps",
    }
    benchmark = [
        ROOT / "scripts/run_muxic500.sh",
        "-m",
        "evaluation.coco_sam_segmentation._benchmark",
    ]
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / MODEL.name / "run.sh"
    subprocess.run([*benchmark, "prepare"], check=True, env=env)
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
