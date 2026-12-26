"""Evaluate ControlNet conditioning on the fixed COCO subset with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = {
    "instantx_qwen_controlnet_union": (
        "--qwen-controlnet-union",
        "evaluation.coco_control._benchmark",
    ),
    "sdxl_dexined_controlnet": (
        "--sdxl-dexined",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "sd_controlnet_normal_coco25": (
        "--sd-controlnet-normal",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "sd_controlnet_scribble_coco25": (
        "--sd-controlnet-scribble",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "controlnet_sd15_mlsd_coco25": (
        "--sd-controlnet-mlsd",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "sd_controlnet_mlsd_coco25": (
        "--sd-controlnet-mlsd",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "sd_controlnet_depth_coco25": (
        "--controlnet-depth",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "sd_controlnet_hed_coco25": (
        "--sd-controlnet-hed",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "sd_controlnet_canny_coco25": (
        "--sd-controlnet-canny",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "sd_controlnet_seg_coco25": (
        "--controlnet-seg",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "controlnet_sd15_seg_coco25": (
        "--controlnet-seg",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "controlnet_sd15_softedge_coco25": (
        "--controlnet-softedge",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "controlnet_sd15_scribble_coco25": (
        "--controlnet-scribble",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "controlnet_sd15_normalbae_coco25": (
        "--controlnet-normalbae",
        "evaluation.coco_control._benchmark",
    ),
    "controlnet_sd15_lineart_coco25": (
        "--controlnet-lineart",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "t2i_adapter_lineart_sdxl": (
        "--controlnet-lineart",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "controlnet_v11p_sd15_canny": (
        "--controlnet-canny",
        "evaluation.coco_control._benchmark",
    ),
    "controlnet_sd15_shuffle_coco25": (
        "--controlnet-shuffle",
        "evaluation.coco_control._benchmark",
    ),
    "controlnet_sd15_depth_coco25": (
        "--controlnet-depth",
        "evaluation.coco_control._benchmark_MLU590",
    ),
    "flux_surface_normals_controlnet": (
        "--controlnet-normalbae",
        "evaluation.coco_control._benchmark",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=BENCHMARKS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "coco-control-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runtime, module = BENCHMARKS[args.model]
    benchmark = [ROOT / "scripts/run_mlu590.sh", runtime, "-m", module]
    subprocess.run([*benchmark, "prepare", args.model], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score", args.model], env=env, check=True)


if __name__ == "__main__":
    main()
