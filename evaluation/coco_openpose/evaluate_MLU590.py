"""Generate and score the COCO val2014 OpenPose subset on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "thibaud_openpose_sdxl",
            "raulc_flux_openpose",
            "t2i_adapter_openpose_sdxl",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = ROOT / "tianyi/models" / args.model / "config.json"
    size = json.loads(config.read_text())["sampling"]["width"]
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "coco_openpose_mlu590"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [ROOT / "scripts/run_mlu590.sh", "--vbench-cpu", "-m"]
    subprocess.run(
        [*benchmark, "evaluation.coco_openpose.prepare", "--size", str(size)],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*benchmark, "evaluation.coco_openpose.score", "--device", "cpu"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
