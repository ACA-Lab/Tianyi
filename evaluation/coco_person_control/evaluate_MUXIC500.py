"""Evaluate SDXL ControlNet on C500 using the same 100 control maps as A100."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = "evaluation.coco_person_control._benchmark"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "diffusers_canny_sdxl",
            "diffusers_depth_sdxl",
            "diffusers_zoe_depth_sdxl",
            "xinsir_openpose_sdxl",
            "xinsir_canny_sdxl",
            "xinsir_union_sdxl",
        ],
    )
    parser.add_argument(
        "--conditions-dir", type=Path, help="A100 control maps to read on C500."
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare the public COCO control maps on A100 and exit.",
    )
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model
    if args.prepare_only:
        output = args.output_dir or default / "coco_person_control"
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
            env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
            check=True,
        )
        return

    conditions = args.conditions_dir or default / "coco_person_control/conditions"
    output = args.output_dir or default / "coco_person_control_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51",
        "TIANYI_MUXI_OMP_NUM_THREADS": "6",
    }
    if args.model == "diffusers_canny_sdxl":
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/sd15-controlnet"
        )
    runner = ROOT / "scripts/run_muxic500.sh"
    if (
        args.model
        in {"diffusers_canny_sdxl", "xinsir_canny_sdxl", "xinsir_openpose_sdxl"}
        and args.conditions_dir is None
    ):
        subprocess.run(
            [runner, "--cpu", "-m", BENCHMARK, "prepare", args.model],
            env=env,
            check=True,
        )
        conditions = output / "conditions"
    env["TIANYI_ASSET_DIR"] = str(conditions.resolve(strict=True))
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run(
        [runner, "--cpu", "-m", BENCHMARK, "requests", args.model], env=env, check=True
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([runner, "-m", BENCHMARK, "score", args.model], env=env, check=True)


if __name__ == "__main__":
    main()
