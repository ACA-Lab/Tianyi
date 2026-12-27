"""Generate and score the 100 COCO-derived SAM conditions on Ascend 910B."""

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
        default=Path("outputs") / MODEL.name / "coco_sam100",
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/sam:/opt/sd1",
    }
    benchmark = [
        "bash",
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.coco_sam_segmentation._benchmark_ascend910b",
    ]
    launcher = ROOT / "tianyi/platforms/Ascend_910B" / MODEL.name / "run.sh"
    subprocess.run([*benchmark, "prepare"], check=True, env=env)
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "score"], check=True, env=env)


if __name__ == "__main__":
    main()
