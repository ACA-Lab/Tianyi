"""Evaluate a MUXI C500 model on the fixed 50-image ImgEdit subset."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(
    models=(
        "whitebox_cartoonizer",
        "anime_background_gan_miyazaki",
        "anime_background_gan_shinkai",
        "radames_instruct_pix2pix",
        "sd2_inpainting",
        "sd_turbo_img2img",
        "flux1_fill_dev",
        "dreamer_sdxl_controlnet_inpaint",
        "lcm_lora_sdxl",
        "qwen_image_edit_2509_fusion",
        "qwen_edit_relight",
        "qwen_edit_2509_photous",
        "qwen_edit_next_scene",
        "qwen_edit_general_remover",
        "joyfox_qwen_meitu",
        "qwen_image_edit_2509",
        "qwen_image_edit_2511",
        "qwen_image_edit_2511_fp8",
    ),
    benchmark="imgedit",
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--judge-dir", help="Container path to the pinned Judge")
    parser.add_argument(
        "--phase", choices=["all", "prepare", "generate", "score"], default="all"
    )
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / f"{benchmark}50_muxic500"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"

    if args.phase in {"all", "prepare"}:
        subprocess.run(
            [runner, "--cpu", "-m", f"evaluation.{benchmark}._benchmark", "50"],
            env=env,
            check=True,
        )
    if args.phase in {"all", "generate"}:
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    if args.phase in {"all", "score"}:
        judge = [runner, "-m", "evaluation.imgedit._judge", "--device-map", "cuda:0"]
        if args.judge_dir:
            judge.extend(["--model-dir", args.judge_dir])
        subprocess.run(judge, env=env, check=True)


if __name__ == "__main__":
    main()
