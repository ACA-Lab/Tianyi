"""Evaluate MetaX C500 ControlNet outputs on COCO and ToonOut."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.coco_control.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "controlnet_v11p_sd15_canny",
            "sd_controlnet_canny_coco25",
            "sd_controlnet_depth_coco25",
            "sd_controlnet_hed_coco25",
            "sd_controlnet_mlsd_coco25",
            "sd_controlnet_normal_coco25",
            "sd_controlnet_openpose_coco25",
            "sd_controlnet_scribble_coco25",
            "sd_controlnet_seg_coco25",
            "controlnet_sd15_depth_coco25",
            "controlnet_sd15_lineart_anime_toonout25",
            "controlnet_sd15_lineart_coco25",
            "controlnet_sd15_mlsd_coco25",
            "controlnet_sd15_normalbae_coco25",
            "controlnet_sd15_openpose_coco25",
            "controlnet_sd15_scribble_coco25",
            "controlnet_sd15_seg_coco25",
            "controlnet_sd15_softedge_coco25",
            "controlnet_sd15_shuffle_coco25",
            "flux_surface_normals_controlnet",
            "instantx_qwen_controlnet_union",
            "sdxl_dexined_controlnet",
            "t2i_adapter_lineart_sdxl",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    config = ROOT / "tianyi/models" / args.model / "config.json"
    settings = json.loads(config.read_text())
    dataset = settings.get("condition_dataset", "coco_control")
    count = (
        len(settings["condition_indices"]) if "condition_indices" in settings else 25
    )
    subset = Path(settings.get("condition_fixtures", f"{dataset}{count}")).stem
    output = args.output_dir or ROOT / "outputs" / args.model / f"{subset}_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/sd15-controlnet:/opt/tianyi/controlnet-aux010",
    }
    if settings["coco_condition"] in ("depth", "dpt_normals", "coco_pose"):
        # Match the DPT and CLIP processors used in the reference runs.
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/sd15-controlnet:/opt/tianyi/transformers-4.51"
        )
    elif settings["coco_condition"] == "mlsd":
        env["TIANYI_MUXI_OMP_NUM_THREADS"] = "6"
        env["PYTORCH_ENABLE_SAME_RAND_A100"] = "1"
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/sd15-controlnet:"
            "/opt/tianyi/transformers-4.51:/opt/tianyi/controlnet-aux010"
        )
    elif settings["coco_condition"] == "segmentation":
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/sd15-controlnet:/opt/tianyi/transformers-4.57"
        )
    elif settings["coco_condition"] == "normalbae":
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/sd15-controlnet:/opt/tianyi/controlnet-aux003"
        )
    elif settings["coco_condition"] == "lineart_384":
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/sd15-controlnet:/opt/tianyi/controlnet-aux007"
        )
    elif settings["coco_condition"] == "dexined":
        env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/sd15-controlnet:/opt/tianyi"
    benchmark = [ROOT / "scripts/run_muxic500.sh"]
    if settings["coco_condition"] in ("canny", "normalbae", "shuffle"):
        benchmark.append("--cpu")
    benchmark.extend(["-m", f"evaluation.{dataset}._benchmark"])
    if not args.score_only:
        subprocess.run([*benchmark, "prepare", args.model], check=True, env=env)
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], check=True, env=env
        )
    subprocess.run([*benchmark, "score", args.model], check=True, env=env)


if __name__ == "__main__":
    main()
