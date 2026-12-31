"""Evaluate SDXL ControlNet on 100 COCO images with depth or Canny conditions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = "evaluation.coco_person_control._benchmark"
XINSIR = ("xinsir_canny_sdxl", "xinsir_union_sdxl")
LOCAL = ("diffusers_canny_sdxl", *XINSIR)
MODELS = [*LOCAL, "diffusers_depth_sdxl", "diffusers_zoe_depth_sdxl"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare conditions only. Diffusers depth models require A100 for this step.",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir
        or ROOT / "outputs" / args.model / "coco_person_control-ascend910b"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/sd1:/opt/sd15"
    runner = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m", BENCHMARK]
    if args.model in LOCAL:
        subprocess.run(
            [*runner, "prepare", args.model, "--ascend"], env=env, check=True
        )
        if args.prepare_only:
            return
    elif args.prepare_only:
        config = ROOT / "tianyi/models" / args.model / "config.json"
        profile = json.loads(config.read_text())["evaluation_profile"]
        subprocess.run(
            [
                ROOT / "scripts/run_a100.sh",
                profile,
                "python",
                "-m",
                BENCHMARK,
                "prepare",
                args.model,
            ],
            env=env,
            check=True,
        )
        return

    if not (output / "conditions").is_dir():
        parser.error(
            "Copy the conditions directory from the A100 preparation run into "
            + str(output)
        )
    launcher = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    subprocess.run([*runner, "requests", args.model, "--ascend"], env=env, check=True)
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    if args.model in XINSIR:
        runner = [
            ROOT / "scripts/run_ascend910b.sh",
            "--bash",
            "-c",
            "OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 "
            'exec python -m "$@"',
            "bash",
            BENCHMARK,
        ]
    subprocess.run([*runner, "score", args.model, "--ascend"], env=env, check=True)


if __name__ == "__main__":
    main()
