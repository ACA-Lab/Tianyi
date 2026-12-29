"""Evaluate SDXL OpenPose on COCO val2014 with Ascend 910B."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.coco_openpose.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["t2i_adapter_openpose_sdxl"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = ROOT / "tianyi/models" / args.model / "config.json"
    size = json.loads(config.read_text())["sampling"]["width"]
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "coco_openpose"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "scripts/run_ascend910b.sh"
    env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/comfy-qwen"
    subprocess.run(
        [runner, "-m", "evaluation.coco_openpose.prepare", "--size", str(size)],
        env=env,
        check=True,
    )
    launcher = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )

    env["TIANYI_ASCEND_PYTHONPATH"] = (
        "/opt/cpu26:/opt/tianyi/coco-openpose:/opt/sam:"
        "/usr/local/lib/python3.10/site-packages:/opt/vbench"
    )
    subprocess.run(
        [
            runner,
            "--bash",
            "-c",
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0 MKL_NUM_THREADS=8 "
            "OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 "
            "exec python -m evaluation.coco_openpose.score --device cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
