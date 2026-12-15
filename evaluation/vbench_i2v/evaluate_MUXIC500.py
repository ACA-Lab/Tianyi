"""Evaluate MetaX C500 video generation on the frozen VBench I2V prompts."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.vbench_i2v.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "abot_world_0_5b_lf",
            "allegro_ti2v",
            "alayaworld",
            "animatediff_sparsectrl_rgb",
            "ati",
            "bullerwins_wan22_i2v_a14b_q3_k_s",
            "calcuis_ltxv_097_distilled_bf16",
            "chronoedit_14b_q3_k_s",
            "cogvideox_camera_motion",
            "cogvideox_fun_2b_inp",
            "cosmos_7b_video2world_fp8",
            "diffusion_as_shader",
            "fancyvideo_i2v",
            "humo_1_7b",
            "hunyuan_video15_720p_i2v_q4_k_s",
            "hunyuanworld_voyager",
            "hunyuan_video_i2v_q4_1",
            "i2vgen_xl",
            "lingbot_13b_comfy",
            "lingbot_world_v2_causal_fast_diffusers",
            "lingbot_world_v2_comfy",
            "livetalk",
            "ltx097_canny_control",
            "ltx097_depth_control",
            "ltx23_bodypositivity",
            "ltx23_cinemagraph_lora",
            "ltx23_distilled_diffusers_i2v",
            "ltx23_dual_character",
            "ltx23_googlyeyes",
            "ltx23_iced_insight",
            "ltx23_lora_daddy_transition",
            "ltx23_runexx_workflows",
            "ltx23_10eros_int8_convrot",
            "ltx23_image_to_video",
            "ltx23_split_distilled",
            "ltx2_cakeify",
            "ltx2_eat",
            "ltx2_hydraulic_press",
            "ltx2_ic_lora_detailer",
            "ltx2_lora_tear",
            "ltx2_squish",
            "ltx_audio_reactive",
            "ltx_video_098_13b_dev",
            "ltx_video_098_13b_distilled",
            "ltx_10eros",
            "ltx_10eros_v1_gguf",
            "ltx_10eros_v1_2_gguf",
            "ltx_10eros_v1_split",
            "ltxv_095_q3_k_s",
            "ltxv_096_distilled_q4_k_m",
            "ltxv_097_dev_q4_k_m",
            "ltxv_097_distilled_q4_k_m",
            "ltxv_098_distilled_q4_k_m",
            "ltxv_09_q4_k_m",
            "magref_wan21_i2v_q6_k",
            "matrix_game_3",
            "mova_360p",
            "phantom_wan_1_3b",
            "pusa_v1",
            "pusa_wan22_v1",
            "remade_gun_shooting",
            "remade_360_orbit",
            "remade_jungle",
            "remade_car_chase",
            "remade_crane_up",
            "remade_dolly_effect",
            "remade_crush",
            "remade_arc_shot",
            "remade_crash_zoom_in",
            "remade_deflate",
            "remade_inflate",
            "remade_rotate",
            "remade_explode",
            "remade_fantasy_landscapes",
            "remade_squish",
            "remade_muscle",
            "remade_electrify",
            "remade_laughing",
            "remade_kissing",
            "seine",
            "remade_super_saiyan",
            "remade_painting",
            "remade_puppy",
            "sana_wm",
            "self_forcing_21_i2v_f16",
            "singularity_ltx23_omnicine",
            "skyreels_v1_hunyuan_i2v",
            "skyreels_v2_i2v_1_3b_540p_native",
            "skyreels_v2_i2v_540p_q3_k_s",
            "skyreels_v2_vace_q3_k_s",
            "stable_animator",
            "stable_video_diffusion_img2vid",
            "stable_video_diffusion_xt",
            "storymem",
            "thudm_cogvideox_5b_i2v",
            "vace_wan21_1_3b_preview",
            "vdo_svd_xt_1_1",
            "vbvr_ltx23",
            "video_as_prompt_cogvideox_5b",
            "video_as_prompt_wan21_14b",
            "wan21_cyberpunk_realistic",
            "wan21_flf2v_q3_k_s",
            "wan22_i2v_arcshot",
            "wan21_fusionx_vace_fp8",
            "wan21_fun_inp_14b_q4_k_m",
            "wan21_fusionx_vace_q6_k",
            "wan21_i2v_480p_q4_k_m",
            "wan21_i2v_fusionx_q6_k",
            "wan21_lightx2v_i2v_14b",
            "wan21_lightx2v_720p_step_cfg_distill",
            "wan21_native_vace_1_3b",
            "wan21_vace_1_3b_q4_k_m_repaired",
            "wan22_fun_5b_control",
            "wan22_fun_a14b_control",
            "wan22_bernini_fp8",
            "wan22_fun_a14b_inp",
            "wan22_general_i2v_lora",
            "wan22_i2v_a14b_q6_k",
            "wan22_i2pee_v4",
            "wan22_i2v_orbit_shot",
            "wan22_i2v_seko_v1",
            "wan22_scat_i2v",
            "wan22_sprite_animation",
            "wan22_ti2v_5b_turbo_q3_k_l",
            "dreamx_world_5b_cam",
            "zai_cogvideox_15_5b_i2v",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "vbench-i2v15-muxic500"
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    frames = (
        config.get("vbench_i2v_expected_frames")
        or {
            "calcuis_ltxv_097_distilled_bf16": 49,
            "dreamx_world_5b_cam": 33,
            "livetalk": 81,
            "ltx2_cakeify": 121,
            "ltx2_squish": 65,
            "ltx_10eros_v1_2_gguf": 97,
            "ltx23_dual_character": 33,
            "ltx23_googlyeyes": 17,
            "ltx_10eros_v1_split": 33,
            "ltxv_097_distilled_q4_k_m": 97,
            "magref_wan21_i2v_q6_k": 17,
            "remade_crane_up": 49,
            "remade_explode": 49,
            "remade_fantasy_landscapes": 9,
            "remade_kissing": 49,
            "remade_dolly_effect": 33,
            "remade_inflate": 33,
            "remade_rotate": 33,
            "remade_squish": 33,
            "self_forcing_21_i2v_f16": 49,
            "sana_wm": 8,
            "singularity_ltx23_omnicine": 33,
            "stable_animator": 16,
            "skyreels_v2_i2v_1_3b_540p_native": 97,
            "wan21_cyberpunk_realistic": 17,
            "wan21_fun_inp_14b_q4_k_m": 49,
            "wan21_fusionx_vace_q6_k": 49,
            "wan21_i2v_fusionx_q6_k": 121,
            "wan21_lightx2v_720p_step_cfg_distill": 9,
            "wan22_sprite_animation": 25,
            "remade_muscle": 33,
        }.get(args.model)
        or config["sampling"]["num_frames"]
    )
    metric = config.get("vbench_i2v_metric")
    gpu_background = config.get("vbench_i2v_gpu_background", False)
    cpu_score = config.get("vbench_i2v_score_device") == "cpu" or args.model in {
        "allegro_ti2v",
        "ati",
        "i2vgen_xl",
        "calcuis_ltxv_097_distilled_bf16",
        "diffusion_as_shader",
        "hunyuan_video15_720p_i2v_q4_k_s",
        "hunyuanworld_voyager",
        "lingbot_world_v2_causal_fast_diffusers",
        "livetalk",
        "ltx097_canny_control",
        "ltx23_cinemagraph_lora",
        "ltx23_dual_character",
        "ltx23_googlyeyes",
        "ltx23_10eros_int8_convrot",
        "ltx23_runexx_workflows",
        "ltx23_split_distilled",
        "ltx2_eat",
        "ltx2_squish",
        "ltx_10eros",
        "ltx_10eros_v1_gguf",
        "ltx_10eros_v1_2_gguf",
        "ltx_10eros_v1_split",
        "ltxv_097_dev_q4_k_m",
        "ltxv_097_distilled_q4_k_m",
        "magref_wan21_i2v_q6_k",
        "matrix_game_3",
        "pusa_wan22_v1",
        "remade_crane_up",
        "remade_dolly_effect",
        "remade_deflate",
        "remade_inflate",
        "remade_rotate",
        "remade_kissing",
        "remade_explode",
        "remade_fantasy_landscapes",
        "remade_squish",
        "remade_muscle",
        "sana_wm",
        "self_forcing_21_i2v_f16",
        "singularity_ltx23_omnicine",
        "stable_animator",
        "skyreels_v1_hunyuan_i2v",
        "skyreels_v2_i2v_1_3b_540p_native",
        "skyreels_v2_i2v_540p_q3_k_s",
        "skyreels_v2_vace_q3_k_s",
        "wan21_cyberpunk_realistic",
        "wan21_flf2v_q3_k_s",
        "wan21_fun_inp_14b_q4_k_m",
        "wan21_fusionx_vace_q6_k",
        "wan21_i2v_fusionx_q6_k",
        "wan22_i2v_arcshot",
        "wan21_lightx2v_i2v_14b",
        "wan21_lightx2v_720p_step_cfg_distill",
        "wan21_vace_1_3b_q4_k_m_repaired",
        "wan22_i2v_a14b_q6_k",
        "wan22_i2v_orbit_shot",
        "wan22_scat_i2v",
        "wan22_sprite_animation",
        "cogvideox_fun_2b_inp",
        "wan22_fun_5b_control",
        "wan22_ti2v_5b_turbo_q3_k_l",
        "dreamx_world_5b_cam",
        "zai_cogvideox_15_5b_i2v",
    }
    runner = ROOT / "scripts/run_muxic500.sh"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    }
    if not args.score_only:
        dataset_command = [runner, "--cpu", "-m", "evaluation.vbench_i2v._dataset"]
        if args.model == "hunyuanworld_voyager":
            if not (output / "a100-noise").is_dir():
                raise FileNotFoundError(
                    f"Capture the A100 initial noise in {output / 'a100-noise'}"
                )
            dataset_command.extend(["--initial-noise-dir", "/outputs/a100-noise"])
        subprocess.run(dataset_command, env=env, check=True)
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [
                launcher,
                "--requests",
                "/outputs/requests.jsonl",
                *config.get("vbench_i2v_inference_args", []),
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            runner,
            *(["--cpu"] if cpu_score and not gpu_background else []),
            "-m",
            "evaluation.vbench_i2v._score_MUXIC500",
            "--expected-frames",
            str(frames),
            *(["--metric-name", metric] if metric else []),
            *(["--device", "cpu"] if cpu_score else []),
            *(["--gpu-background"] if gpu_background else []),
            *(["--disable-tf32"] if config.get("vbench_i2v_disable_tf32") else []),
            *(
                ["--exclude-camera-motion"]
                if config.get("vbench_i2v_exclude_camera_motion")
                else []
            ),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
