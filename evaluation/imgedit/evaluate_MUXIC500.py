"""Evaluate a MUXI C500 model on the fixed 50-image ImgEdit subset."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(
    models=(
        "whitebox_cartoonizer",
        "anime_background_gan_hosoda",
        "anime_background_gan_miyazaki",
        "anime_background_gan_shinkai",
        "radames_instruct_pix2pix",
        "diffree",
        "dra_ctrl",
        "sd2_inpainting",
        "waifu_inpaint_xl",
        "stable_diffusion_v1_5_img2img",
        "sd_turbo_img2img",
        "realvisxl_v4_inpainting",
        "dreamshaper_8_inpainting",
        "sdxl_inpainting_0_1",
        "benjamin_paine_sd15_inpainting",
        "sdxl_turbo_img2img",
        "kolors_inpainting",
        "kolors_img2img",
        "sdxl_base_1_img2img",
        "flux1_fill_dev",
        "flux_dev_edit_v0",
        "flux1_kontext_dev",
        "flux1_kontext_dev_fp8",
        "inscene_kontext_lora",
        "kontext_big_head_lora",
        "kontext_make_person_real",
        "glass_prism_kontext_lora",
        "overlay_kontext_lora",
        "isometric_game_assets_kontext_lora",
        "hxhy_realistic_kontext_lora",
        "extract_clothes_kontext_lora",
        "extract_clothes_v2_kontext_lora",
        "zoom_out_kontext_lora",
        "fuse_it_kontext_lora",
        "flux2_dev",
        "flux2_dev_nvfp4_edit",
        "flux2_klein_4b_edit",
        "flux2_klein_4b_fp8_edit",
        "flux2_klein_9b_edit",
        "flux2_klein_9b_fp8_edit",
        "texture2albedo_v2",
        "flux2_klein_9b_nvfp4_edit",
        "flux2_klein_base_4b_edit",
        "klein_360_erp_outpaint",
        "unsloth_flux2_klein_base_4b_gguf",
        "quantstack_klein_9b_kv_gguf",
        "flux2_klein_base_4b_nvfp4_edit",
        "flux2_klein_base_9b_edit",
        "flux2_klein_base_9b_nvfp4_edit",
        "klein_background_remove_lora",
        "klein_object_remove_lora",
        "klein_outpaint_lora",
        "qwen_edit_anything2real",
        "qwen_edit_2511_multiple_angles",
        "flux2_dev_bnb_4bit_edit",
        "flux2_klein_kv_9b_edit",
        "qwen_edit_multiple_characters",
        "edit_r1_qwen_2509",
        "joyai_image_edit",
        "qwen_edit_2511_real_characters",
        "qwen_edit_studio_delight",
        "qwen_edit_object_remover_v2",
        "general_remover_kontext_lora",
        "ios_emoji_kontext_lora",
        "turnaround_sheet_kontext_lora",
        "sketch_to_image_kontext_lora",
        "light_fix_kontext_lora",
        "realism_detailer_kontext_lora",
        "mit_svdq_int4_flux_fill",
        "nunchaku_flux_kontext",
        "nunchaku_flux_fill",
        "dreamomni2",
        "omniconsistency",
        "step1x_edit_i1258",
        "nextstep_1_large_edit",
        "step1x_edit_v1p2_preview",
        "step1x_edit_v1p2",
        "krea2_reid",
        "qwen_edit_lora_collection",
        "qwen_edit_2511_object_adder",
        "qwen_edit_extract_texture",
        "qwen_edit_apply_texture",
        "qwen_edit_anything_to_real",
        "qwen_edit_skin",
        "virtual_tryon_kontext_lora",
        "qwen_edit_extract_outfit",
        "peteromallet_qwen_edit_inscene",
        "qwen_face_to_portrait",
        "qwen_green_screen_inpainting",
        "klein_zoom_lora",
        "klein_virtual_tryoff",
        "klein_blueprint_wireframe",
        "klein_spritesheet_lora",
        "klein_refcontrol_canny",
        "flux2_klein_9b_mannequin",
        "unsloth_kontext_gguf",
        "quantstack_kontext_gguf",
        "fluffy_kontext_lora",
        "controlnet_sd15_inpaint",
        "dreamer_sdxl_controlnet_inpaint",
        "controlnet_sd15_instructpix2pix",
        "controlnet_sd15_tile",
        "t2i_adapter_canny_sdxl",
        "sd15_brightness_controlnet",
        "lcm_lora_sd15",
        "lcm_lora_sdxl",
        "lcm_sdxl",
        "lcm_ssd_1b",
        "lcm_lora_ssd_1b",
        "sdxl_instructpix2pix_768",
        "ip_adapter_instruct",
        "gpt_image_edit",
        "ic_custom",
        "instruct_cartoonizer",
        "instructir",
        "fixer",
        "maxim_s3_sidd",
        "lbm_relighting",
        "instantx_qwen_controlnet_inpaint",
        "joyai_image_edit_plus_comfyui",
        "fibo_edit_rmbg",
        "umo_omnigen2",
        "omnigen_v1",
        "yoso_delight",
        "qwen_image_edit_2509_fusion",
        "qwen_edit_2509_workflow",
        "qwen_edit_relight",
        "qwen_edit_2509_photous",
        "qwen_edit_next_scene",
        "qwen_edit_general_remover",
        "joyfox_qwen_meitu",
        "qwen_image_edit",
        "qwen2vl_flux",
        "qwen_image_edit_2509",
        "qwen_image_edit_2511",
        "panelpainter",
        "qwen_image_edit_2511_fp8",
        "qwen_image_edit_2511_sdnq",
        "firered_image_edit_1",
        "qwen_edit_flat_log_color",
        "qwen_edit_book_flatten",
        "qwen_edit_insubject",
        "qwen_edit_thisperson",
        "qwen_edit_2511_ultra_realistic_portrait",
        "quantstack_qwen_image_edit_2509_gguf",
        "unsloth_qwen_image_edit_2511_gguf",
        "vantage_qwen_image_edit_2511_gguf",
        "calcuis_qwen_image_edit_gguf",
    ),
    benchmark="imgedit",
    settings=None,
    judge_pythonpaths=None,
    judge_device_map="cuda:0",
    judge_fast_processor=False,
    judge_sdpa=False,
):
    output_name = benchmark if benchmark.endswith("50") else f"{benchmark}50"
    parser = argparse.ArgumentParser(
        description=f"Evaluate the fixed {output_name} benchmark on MetaX C500."
    )
    parser.add_argument("--model", choices=models, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--judge-dir", help="Container path to the pinned Judge")
    parser.add_argument(
        "--phase", choices=["all", "prepare", "generate", "score"], default="all"
    )
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / f"{output_name}_muxic500"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"

    if args.phase in {"all", "prepare"}:
        prepare = [runner, "--cpu", "-m", f"evaluation.{benchmark}._benchmark", "50"]
        if isinstance(settings, Path):
            prepare.append(str(settings.relative_to(ROOT)))
        elif settings:
            prepare.append(f"tianyi/models/{args.model}/{settings}")
        elif benchmark == "imgedit":
            instructions = (
                ROOT / "tianyi/models" / args.model / "imgedit_instructions.json"
            )
            if instructions.is_file():
                prepare.append(str(instructions.relative_to(ROOT)))
        descriptions = (
            Path("evaluation")
            / benchmark
            / "source_descriptions"
            / f"{args.model}.json"
        )
        if (ROOT / descriptions).is_file():
            prepare.extend(["--source-descriptions", str(descriptions)])
        subprocess.run(
            prepare,
            env=env,
            check=True,
        )
    if args.phase in {"all", "generate"}:
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    if args.phase in {"all", "score"}:
        if args.model in ("flux2_klein_kv_9b_edit", "qwen_edit_lora_collection"):
            env.pop("MUXI_SECOND_RENDER_DEVICE", None)
        cpu_judge = judge_device_map == "cpu" or args.model in (
            "firered_image_edit_1",
            "fixer",
            "keras_zero_dce",
            "klein_refcontrol_canny",
        )
        if args.model in (
            "blitz_head_swap",
            "kontext_big_head_lora",
            "kolors_inpainting",
            "kolors_img2img",
            "realvisxl_v4_inpainting",
            "dreamshaper_8_inpainting",
            "sdxl_inpainting_0_1",
            "controlnet_sd15_inpaint",
            "dreamer_sdxl_controlnet_inpaint",
            "controlnet_sd15_instructpix2pix",
            "controlnet_sd15_tile",
            "t2i_adapter_canny_sdxl",
            "sd15_brightness_controlnet",
            "benjamin_paine_sd15_inpainting",
            "sdxl_turbo_img2img",
            "fuse_it_kontext_lora",
            "extract_clothes_kontext_lora",
            "gpt_image_edit",
            "ic_custom",
            "instruct_cartoonizer",
            "lcm_sdxl",
            "lcm_ssd_1b",
            "lcm_lora_ssd_1b",
            "sdxl_instructpix2pix_768",
            "ip_adapter_instruct",
            "idm_vton",
            "krea2_outfit_transfer",
            "cat_tryoff_flux",
            "klein_background_remove_lora",
            "klein_object_remove_lora",
            "klein_outpaint_lora",
            "qwen_edit_anything2real",
            "qwen_edit_2511_multiple_angles",
            "flux2_dev_bnb_4bit_edit",
            "flux2_klein_kv_9b_edit",
            "qwen_edit_multiple_characters",
            "edit_r1_qwen_2509",
            "joyai_image_edit",
            "qwen_edit_2511_real_characters",
            "qwen_edit_studio_delight",
            "qwen_edit_object_remover_v2",
            "general_remover_kontext_lora",
            "ios_emoji_kontext_lora",
            "turnaround_sheet_kontext_lora",
            "sketch_to_image_kontext_lora",
            "light_fix_kontext_lora",
            "realism_detailer_kontext_lora",
            "mit_svdq_int4_flux_fill",
            "nunchaku_flux_kontext",
            "nunchaku_flux_fill",
            "dreamomni2",
            "omniconsistency",
            "step1x_edit_i1258",
            "nextstep_1_large_edit",
            "step1x_edit_v1p2_preview",
            "step1x_edit_v1p2",
            "krea2_reid",
            "qwen_edit_lora_collection",
            "qwen_edit_2511_object_adder",
            "qwen_edit_extract_texture",
            "qwen_edit_apply_texture",
            "qwen_edit_anything_to_real",
            "qwen_edit_skin",
            "virtual_tryon_kontext_lora",
            "qwen_edit_extract_outfit",
            "peteromallet_qwen_edit_inscene",
            "qwen_face_to_portrait",
            "qwen_green_screen_inpainting",
            "klein_zoom_lora",
            "leon_klein_9b_matching_pose",
            "quantstack_kontext_gguf",
            "vantage_qwen_image_edit_2511_gguf",
            "quantstack_klein_9b_kv_gguf",
            "unsloth_flux2_klein_base_4b_gguf",
            "omnigen_v1",
        ):
            judge_device_map = "auto"
        judge = [
            runner,
            *(["--cpu"] if cpu_judge else []),
            "-m",
            "evaluation.imgedit._judge",
            "--device-map",
            "cpu" if cpu_judge else judge_device_map,
        ]
        if args.judge_dir:
            judge.extend(["--model-dir", args.judge_dir])
        config = ROOT / "tianyi/models" / args.model / "config.json"
        options = (
            json.loads(config.read_text())
            if benchmark == "imgedit" and config.is_file()
            else {}
        )
        if options.get("imgedit_primary_excluded_ids"):
            excluded = options["imgedit_primary_excluded_ids"]
            judge.extend(["--primary-exclude", *excluded])
        if args.model == "fluffy_kontext_lora":
            judge.append("--packed-vision")
        if judge_sdpa or args.model in (
            "gpt_image_edit",
            "ic_custom",
            "leon_klein_9b_matching_pose",
            "qwen_multi_angle_lighting",
            "quantstack_kontext_gguf",
            "lcm_lora_sd15",
            "panelpainter",
            "kontext_tryon",
            "dra_ctrl",
        ):
            judge.append("--sdpa")
        if (
            judge_fast_processor
            or options.get("imgedit_fast_processor")
            or args.model in ("keras_zero_dce", "lcm_lora_sd15")
        ):
            judge.append("--fast-processor")
        if args.model in (
            "klein_background_remove_lora",
            "kolors_inpainting",
            "klein_object_remove_lora",
            "klein_outpaint_lora",
            "qwen_edit_anything2real",
            "qwen_edit_2511_multiple_angles",
            "flux2_dev_bnb_4bit_edit",
            "flux2_klein_kv_9b_edit",
            "qwen_edit_multiple_characters",
            "edit_r1_qwen_2509",
            "joyai_image_edit",
            "qwen_edit_2511_real_characters",
            "qwen_edit_studio_delight",
            "qwen_edit_object_remover_v2",
            "general_remover_kontext_lora",
            "ios_emoji_kontext_lora",
            "turnaround_sheet_kontext_lora",
            "sketch_to_image_kontext_lora",
            "light_fix_kontext_lora",
            "realism_detailer_kontext_lora",
            "mit_svdq_int4_flux_fill",
            "nunchaku_flux_kontext",
            "nunchaku_flux_fill",
            "dreamomni2",
            "omniconsistency",
            "step1x_edit_i1258",
            "nextstep_1_large_edit",
            "step1x_edit_v1p2_preview",
            "step1x_edit_v1p2",
            "krea2_reid",
            "qwen_edit_lora_collection",
            "qwen_edit_2511_object_adder",
            "qwen_edit_extract_texture",
            "qwen_edit_apply_texture",
            "qwen_edit_anything_to_real",
            "qwen_edit_skin",
            "virtual_tryon_kontext_lora",
            "peteromallet_qwen_edit_inscene",
            "qwen_face_to_portrait",
            "qwen_green_screen_inpainting",
            "klein_zoom_lora",
            "lcm_lora_ssd_1b",
            "sdxl_instructpix2pix_768",
            "krea2_outfit_transfer",
        ):
            env["TIANYI_MUXI_OMP_NUM_THREADS"] = "6"
        pythonpath = (judge_pythonpaths or {}).get(args.model)
        if pythonpath:
            env["TIANYI_MUXI_PYTHONPATH"] = pythonpath
        subprocess.run(judge, env=env, check=True)


if __name__ == "__main__":
    main(
        judge_pythonpaths={
            "realvisxl_v4_inpainting": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "dreamshaper_8_inpainting": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "kolors_inpainting": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "sdxl_inpainting_0_1": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "controlnet_sd15_inpaint": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "dreamer_sdxl_controlnet_inpaint": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "controlnet_sd15_tile": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "t2i_adapter_canny_sdxl": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "sd15_brightness_controlnet": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "controlnet_sd15_instructpix2pix": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "benjamin_paine_sd15_inpainting": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "sdxl_turbo_img2img": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "kontext_big_head_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "extract_clothes_kontext_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "dra_ctrl": "/opt/tianyi/imgedit-judge:/opt/tianyi/qwen-edit",
            "panelpainter": "/opt/tianyi/imgedit-judge:/opt/tianyi/qwen-edit",
            "qwen_image_edit_2511_sdnq": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "qwen_edit_2509_workflow": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "lbm_relighting": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "instructir": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "fixer": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "maxim_s3_sidd": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "lcm_lora_sd15": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "instruct_cartoonizer": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "lcm_sdxl": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "lcm_ssd_1b": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "lcm_lora_ssd_1b": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "sdxl_instructpix2pix_768": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "ip_adapter_instruct": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "gpt_image_edit": "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "ic_custom": "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux1_kontext_dev": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux_dev_edit_v0": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux1_kontext_dev_fp8": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "sdxl_base_1_img2img": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "kolors_img2img": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "stable_diffusion_v1_5_img2img": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "diffree": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "waifu_inpaint_xl": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "inscene_kontext_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "kontext_make_person_real": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "glass_prism_kontext_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "isometric_game_assets_kontext_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "hxhy_realistic_kontext_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "extract_clothes_v2_kontext_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "zoom_out_kontext_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "fuse_it_kontext_lora": "/opt/tianyi/imgedit-judge",
            "flux2_dev": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_dev_nvfp4_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_4b_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_4b_fp8_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_9b_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_9b_fp8_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "texture2albedo_v2": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_9b_nvfp4_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_base_4b_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "klein_360_erp_outpaint": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_base_4b_nvfp4_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_base_9b_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "flux2_klein_base_9b_nvfp4_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "klein_background_remove_lora": "/opt/tianyi/imgedit-judge",
            "klein_object_remove_lora": "/opt/tianyi/imgedit-judge",
            "klein_outpaint_lora": "/opt/tianyi/imgedit-judge",
            "qwen_edit_anything2real": "/opt/tianyi/imgedit-torch-rotary:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_2511_multiple_angles": "/opt/tianyi/imgedit-judge",
            "flux2_dev_bnb_4bit_edit": "/opt/tianyi/imgedit-judge",
            "flux2_klein_kv_9b_edit": "/opt/tianyi/imgedit-judge",
            "qwen_edit_multiple_characters": "/opt/tianyi/imgedit-judge",
            "edit_r1_qwen_2509": "/opt/tianyi/imgedit-judge",
            "joyai_image_edit": "/opt/tianyi/imgedit-judge",
            "qwen_edit_2511_real_characters": "/opt/tianyi/imgedit-judge",
            "qwen_edit_studio_delight": "/opt/tianyi/imgedit-judge",
            "qwen_edit_object_remover_v2": "/opt/tianyi/imgedit-judge",
            "general_remover_kontext_lora": "/opt/tianyi/imgedit-judge",
            "ios_emoji_kontext_lora": "/opt/tianyi/imgedit-judge",
            "turnaround_sheet_kontext_lora": "/opt/tianyi/imgedit-judge",
            "sketch_to_image_kontext_lora": "/opt/tianyi/imgedit-judge",
            "light_fix_kontext_lora": "/opt/tianyi/imgedit-judge",
            "realism_detailer_kontext_lora": "/opt/tianyi/imgedit-judge",
            "mit_svdq_int4_flux_fill": "/opt/tianyi/imgedit-judge",
            "nunchaku_flux_kontext": "/opt/tianyi/imgedit-judge",
            "nunchaku_flux_fill": "/opt/tianyi/imgedit-judge",
            "dreamomni2": "/opt/tianyi/imgedit-judge",
            "omniconsistency": "/opt/tianyi/imgedit-judge",
            "step1x_edit_i1258": "/opt/tianyi/imgedit-judge",
            "nextstep_1_large_edit": "/opt/tianyi/imgedit-judge",
            "step1x_edit_v1p2_preview": "/opt/tianyi/imgedit-judge",
            "step1x_edit_v1p2": "/opt/tianyi/imgedit-judge",
            "krea2_reid": "/opt/tianyi/imgedit-torch-rotary:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_lora_collection": "/opt/tianyi/imgedit-torch-rotary:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_2511_object_adder": "/opt/tianyi/imgedit-torch-rotary:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_extract_texture": "/opt/tianyi/imgedit-torch-rotary:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_apply_texture": "/opt/tianyi/imgedit-torch-rotary:/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_anything_to_real": "/opt/tianyi/imgedit-judge",
            "qwen_edit_skin": "/opt/tianyi/imgedit-judge",
            "virtual_tryon_kontext_lora": "/opt/tianyi/imgedit-judge",
            "qwen_edit_extract_outfit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "peteromallet_qwen_edit_inscene": "/opt/tianyi/imgedit-judge",
            "qwen_face_to_portrait": "/opt/tianyi/imgedit-judge",
            "qwen_green_screen_inpainting": "/opt/tianyi/imgedit-judge",
            "klein_zoom_lora": "/opt/tianyi/imgedit-judge",
            "klein_virtual_tryoff": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "klein_blueprint_wireframe": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "klein_spritesheet_lora": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "klein_refcontrol_canny": "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51",
            "flux2_klein_9b_mannequin": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "unsloth_kontext_gguf": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "quantstack_kontext_gguf": "/opt/tianyi/transformers-4.57",
            "vantage_qwen_image_edit_2511_gguf": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "quantstack_klein_9b_kv_gguf": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "unsloth_flux2_klein_base_4b_gguf": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.57",
            "instantx_qwen_controlnet_inpaint": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "joyai_image_edit_plus_comfyui": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "fibo_edit_rmbg": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "umo_omnigen2": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "omnigen_v1": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "yoso_delight": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_insubject": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_edit_thisperson": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen_image_edit": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "qwen2vl_flux": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "firered_image_edit_1": "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51",
            "qwen_edit_2511_ultra_realistic_portrait": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "quantstack_qwen_image_edit_2509_gguf": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "unsloth_qwen_image_edit_2511_gguf": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
            "calcuis_qwen_image_edit_gguf": "/opt/tianyi/imgedit-judge:/opt/tianyi/transformers-4.51",
        }
    )
