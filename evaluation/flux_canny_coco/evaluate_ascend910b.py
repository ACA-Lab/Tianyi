"""Evaluate FLUX.1 Canny on COCO val2014 with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from evaluation.flux_canny_coco.score import main
    from tianyi.platforms.Ascend_910B.flux_control import load_pipeline, sampling

    with sampling():
        main(loader=load_pipeline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["flux_1_canny_dev"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco-ascend910b"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.flux_canny_coco.evaluate_ascend910b import evaluate; evaluate()",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/flux:/opt/sd1:/opt/wan",
        },
        check=True,
    )
