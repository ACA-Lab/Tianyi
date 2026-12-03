"""Generate and score the COCO val2014 OpenPose subset on an A100."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=[
            "thibaud_openpose_sdxl",
            "t2i_adapter_openpose_sdxl",
            "raulc_flux_openpose",
        ],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = ROOT / "tianyi/models" / args.model
    size = json.loads((model / "config.json").read_text())["sampling"]["width"]
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "coco_openpose"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.coco_openpose.prepare",
            "--size",
            str(size),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            launcher,
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.coco_openpose.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
