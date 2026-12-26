"""Evaluate pose adherence on the frozen COCO val2014 subset on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.coco_openpose.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "raulc_flux_openpose",
            "thibaud_openpose_sdxl",
            "t2i_adapter_openpose_sdxl",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "coco_openpose_muxic500"
    ).resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        model = ROOT / "tianyi/models" / args.model
        size = json.loads((model / "config.json").read_text())["sampling"]["width"]
        subprocess.run(
            [
                runner,
                "--cpu",
                "-m",
                "evaluation.coco_openpose.prepare",
                "--size",
                str(size),
            ],
            env=env,
            check=True,
        )
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    score = ["-m", "evaluation.coco_openpose.score"]
    if args.model == "raulc_flux_openpose":
        subprocess.run([runner, *score], env=env, check=True)
    else:
        subprocess.run(
            [runner, "--cpu", *score, "--device", "cpu"], env=env, check=True
        )


if __name__ == "__main__":
    main()
