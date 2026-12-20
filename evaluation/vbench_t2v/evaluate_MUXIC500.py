"""Evaluate MetaX C500 video generation on the frozen VBench T2V prompts."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.vbench_t2v.evaluate import ROOT, write_requests

FRAMES = {
    "animegen_t2v": 81,
    "aidealab_videojp": 48,
    "amd_hummingbird_t2v": 26,
    "alice_t2v_14b_moe": 81,
    "animatediff_lightning_8step": 16,
    "animatediff_lora_v1_5_3": 16,
    "animatediff_lora_pan_left": 16,
    "animatediff_lora_pan_right": 16,
    "animatediff_lora_tilt_down": 16,
    "animatediff_lora_zoom_in": 16,
    "animatediff_lora_zoom_out": 16,
    "animatediff_motion_v14": 8,
    "animatediff_motion_v15_2": 16,
    "animatediff_motion_v15_3": 16,
    "animov_0_1_1": 8,
    "anyflow_far_wan_13b": 81,
    "anyflow_far_wan_14b": 81,
    "arcane_jinx_ltx": 33,
    "bernini_r_1_3b": 33,
    "bernini_r_1_3b_diffusers": 81,
    "bernini_r_gguf_q4_k_m": 33,
    "bernini_r_lightx2v_4step": 49,
    "bernini_r_mlx_bf16": 33,
    "bernini_r_mlx_int4": 33,
    "boreal_hl_v1": 17,
    "calcuis_hunyuan_video_gguf": 73,
    "calcuis_ltxv_096_dev_f16": 65,
    "calcuis_mochi_fp8": 25,
    "candle_ltx_video_098_2b": 97,
    "causal_forcing": 81,
    "causvid": 81,
    "cinescale_1_3b": 17,
    "cogvideox_disney_3000": 49,
    "cogvideox_disney_4000": 49,
    "cogvideox_fun_v11_reward_loras": 49,
    "cogvideox_fun_v15_5b_inp": 53,
    "cogvideox_fun_v15_hps21": 85,
    "contentv_8b": 49,
    "damo_text_to_video": 200,
    "davinci_magihuman_fp8": 101,
    "drex_potat1": 16,
    "echoshot": 119,
    "fable5_ltx": 33,
    "fakevace_22": 81,
    "fancyvideo": 61,
    "fast_hunyuan": 33,
    "fast_hunyuan_q4_0": 97,
    "fastmochi_nf4": 163,
    "hunyuan_cartoon_lora": 33,
    "hunyuan_musubi_heygen_6": 33,
    "hunyuan_video_anime_shots": 129,
    "fastwan22_ti2v_5b_fullattn": 121,
    "fastwan_qad_1_3b": 81,
    "fastwan_qad_1_3b_sa2": 17,
    "hotshot_xl": 8,
    "helios_mid": 33,
    "hunyuan_video_diffusers": 61,
    "hunyuanvideo_tuxemons": 33,
    "hunyuan_video_fp8": 17,
    "hunyuan_video15_480p_t2v": 49,
    "hunyuan_video15_lightx2v_distill": 81,
    "hunyuan_video15_rapid_aio": 121,
    "hyv_reward": 65,
    "kairos_pretrained_480p": 81,
    "kairos_robot_distilled_480p": 81,
    "kool_cogvideox_2b": 49,
    "infinite_zoom_mochi": 38,
    "lightx2v_wan21_causvid": 225,
    "lightx2v_wan21_cfg_distill": 81,
    "llm_grounded_video_diffusion": 8,
    "ghibli_zeroscope_motiondirector": 16,
    "linum_v2_720p": 49,
    "long_animatediff": 32,
    "krea_realtime_video": 105,
    "krea_realtime_video_fp8": 102,
    "ltx_2_19b": 121,
    "ltx23_90s_animation": 17,
    "ltx23_distilled_nvfp4": 33,
    "ltx23_dev_fp8": 121,
    "ltx23_dev_gguf": 33,
    "ltx23_fantasy_realism": 17,
    "ltx23_mlx_fp16_cuda": 49,
    "ltx23_mlx_q4_cuda": 121,
    "ltx23_pixar_toon": 17,
    "ltx23_post_apocalyptic": 17,
    "ltx23_quants": 121,
    "ltx23_transition_lora": 25,
    "ltx23_vr_outpaint": 97,
    "ltx2_camera_dolly_left": 121,
    "ltx2_camera_jib_down": 65,
    "ltx2_clay_stop_motion": 65,
    "hunyuan_video_t2v_q4_k_m": 49,
    "ltx2_fluid_burst": 65,
    "scrappy_pixar_toon": 17,
    "ltx2_deepzoom": 65,
    "wan22_ti2v_5b": 121,
    "wan22_ti2v_5b_native": 121,
    "wan22_ti2v_5b_q6_k": 121,
    "joyai_echo_native": 121,
    "turbowan21_14b_480p": 81,
    "turbowan21_14b_720p": 81,
    "turbowan21_13b_480p": 33,
    "joyai_echo_gguf": 25,
    "joyai_echo_surgical": 33,
    "quantstack_ltx2_dev_q8": 33,
    "remade_animal_documentary": 9,
    "remade_cyberpunk": 33,
    "remade_doom_fps": 33,
    "remade_fire": 9,
    "remade_zoom_call": 29,
    "remade_pov_driving": 29,
    "remade_abandoned_places": 33,
    "flow_oil_wan14b": 9,
    "remade_eye_close_up": 33,
    "remade_pixar": 33,
    "remade_vintage_vhs": 29,
    "ltx_distilled_gguf": 121,
    "ltx_video_0_9_1": 161,
    "ltx_video_091": 161,
    "ltx_video_097_dev": 121,
    "ltx_video_097_distilled": 121,
    "ltxv_arcane_style": 41,
    "ltxv_wallace_gromit": 41,
    "magictime": 16,
    "modelscope_damo_t2v_native": 16,
    "memflow": 117,
    "mobilewan": 17,
    "modelscope_text_to_video_legacy": 16,
    "mochi_1_preview": 79,
    "dcm_hunyuan": 29,
    "hiar": 81,
    "mochi_1_transformer_42": 85,
    "mochi_lora_dissolve": 37,
    "motif_video_2b": 121,
    "motif_video_2b_q5_k_m": 121,
    "motion_consistency_model": 16,
    "musev": 12,
    "lumina_video": 96,
    "moviigen_1_1_q4_k_m": 81,
    "nava": 145,
    "nvidia_wan22_t2v_a14b_nvfp4": 81,
    "longlive_rag": 93,
    "longlive2_5b": 29,
    "shotstream": 81,
    "open_sora_plan_v13": 33,
    "opensora_v2": 129,
    "openvid_stdit": 16,
    "phymotion_causal_forcing": 45,
    "potat1": 12,
    "raven": 81,
    "pyramid_flow_miniflux": 121,
    "pyramid_flow_sd3": 121,
    "rolling_forcing": 81,
    "sana_video_2b_480p": 81,
    "sana_video_2b_480p_native": 81,
    "scaled_ltxv_fp16": 97,
    "self_gradient_forcing": 3849,
    "show_1_base": 29,
    "show_1_sr1": 29,
    "show_1_sr2": 29,
    "skyreels_v2_df_1_3b_540p_native": 129,
    "skyreels_v2_df_14b_540p_native": 97,
    "skyreels_v2_df_14b_720p_native": 121,
    "skyreels_v2_t2v_14b_720p_native": 121,
    "skyreels_v2_t2v_14b_540p_native": 97,
    "spectro_2b": 33,
    "sulphur_2_distill_mlx_q4": 49,
    "sulphur_2_distilled_fp8": 65,
    "sulphur_2_q4_k_m": 241,
    "abiray_sulphur_2_q4_k_m": 241,
    "temporal_diff": 16,
    "text2video_zero_avatar": 4,
    "text2video_zero_arcane": 4,
    "thudm_cogvideox_2b": 49,
    "tuneavideo_bear_guitar": 8,
    "tuneavideo_df_bear_guitar": 3,
    "tuneavideo_redshift_man_skiing": 8,
    "ultrawan_1k": 81,
    "ursa_06b_fsq320": 49,
    "ursa_17b_fsq320": 49,
    "unsloth_ltx2_dev_q4": 33,
    "vantage_ltx2_dev_q4": 33,
    "vantage_ltx23_dev_q4": 33,
    "vdo_animov_512x": 8,
    "t2v_turbo_vc2": 16,
    "videocrafter2": 16,
    "wan21_fun_1_3b_control": 17,
    "wan21_fun_1_3b_inp": 81,
    "wan21_fun_reward_loras": 17,
    "wan21_fun_v11_1_3b_inp": 81,
    "wan21_fun_v11_1_3b_control_camera": 81,
    "wan21_fun_v11_14b_control": 49,
    "wan21_lightx2v_t2v_14b": 81,
    "wan21_longcat_step1000": 81,
    "wan21_longcat_step1500": 81,
    "wan21_longcat_step500": 81,
    "wan21_native_t2v_1_3b": 81,
    "wan_1_3b_exp_e14": 17,
    "wan_alpha_comfy": 33,
    "wan_flat_color_v2": 9,
    "wan21_t2v_1_3b": 81,
    "wan21_t2v_1_3b_f16_gguf": 81,
    "wan21_t2v_1_3b_q4_0": 25,
    "wan21_t2v_fusionx_q6_k": 81,
    "wan21_t2v_lightx2v_distill": 81,
    "wan21_vace_q6_k": 81,
    "wan14b_t2v_fusionix_fp16": 81,
    "wan22_t2v_a14b": 81,
    "wan22_t2v_a14b_q3_k_s": 81,
    "wan22_t2v_a14b_q4_k_m": 57,
    "followcam_redmond_wan": 81,
    "wan22_kinestasis_lora": 49,
    "wan22_scat_t2v": 81,
    "wan22_fun_a14b_reward_loras": 81,
    "wan22_t2v_a14b_native": 17,
    "wan22_unifiedreward_flex": 9,
    "wan22_vace_fun_a14b": 81,
    "zai_cogvideox_15_5b": 81,
    "zai_cogvideox_2b": 49,
    "zai_cogvideox_5b": 49,
    "zeroscope_v2_576w": 24,
}

METRICS = {
    "animegen_t2v": "vbench_macro_mean_16",
    "animatediff_lora_pan_left": "vbench_macro_mean_16",
    "animatediff_lora_pan_right": "vbench_macro_mean_16",
    "animatediff_lora_tilt_down": "vbench_macro_mean_16",
    "animatediff_lora_zoom_in": "vbench_macro_mean_16",
    "animatediff_lora_zoom_out": "vbench_macro_mean_16",
    "echoshot": "vbench_macro_mean_15",
    "alice_t2v_14b_moe": "vbench_t2v_macro_mean_16d_15prompt_seed42-56_1of5_proxy",
    "bernini_r_1_3b": "vbench_macro_mean_16",
    "bernini_r_1_3b_diffusers": "vbench_macro_mean_16_proxy_15prompts_1of5",
    "bernini_r_gguf_q4_k_m": "vbench_t2v_macro_mean_16d_15prompt_seed42-56_1of5_proxy",
    "bernini_r_lightx2v_4step": "vbench_t2v_macro_mean_16d_proxy_15x1",
    "bernini_r_mlx_bf16": "vbench_macro_mean_16_proxy_15prompts_33f",
    "boreal_hl_v1": "vbench_macro_mean_16_proxy_17f_1of5",
    "calcuis_mochi_fp8": "vbench_macro_mean_16dims_T2V_proxy_15prompts_25f_512sq_30step",
    "candle_ltx_video_098_2b": "vbench_macro_mean_16",
    "cinescale_1_3b": "vbench_macro_mean_16_proxy_17f_1of5",
    "cogvideox_fun_v15_5b_inp": "vbench_macro_mean_16",
    "cogvideox_fun_v15_hps21": "vbench_macro_mean_16",
    "contentv_8b": "vbench_macro_mean_16",
    "davinci_magihuman_fp8": "vbench_macro_mean_16_proxy_101f_448x256_15fixtures",
    "fancyvideo": "supplementary_vbench_16d_macro_mean_n=15_video_native61frames",
    "fast_hunyuan": "vbench_macro_mean_16_proxy_33f_1of5",
    "fast_hunyuan_q4_0": "vbench_macro_mean_16_proxy_97f_1of5",
    "fastmochi_nf4": "vbench_macro_mean_16",
    "hunyuan_cartoon_lora": "vbench_macro_mean_16_proxy_33f_1of5",
    "hunyuan_musubi_heygen_6": "vbench_macro_mean_16_proxy_33f_1of5",
    "fastwan22_ti2v_5b_fullattn": "vbench_macro_mean_16",
    "fastwan_qad_1_3b": "vbench_macro_mean_16",
    "fastwan_qad_1_3b_sa2": "vbench_macro_mean_16_proxy_15prompts_17f_3step_a100_sdpa",
    "hotshot_xl": "vbench_macro_mean_16",
    "helios_mid": "vbench_macro_mean_16",
    "hunyuan_video_diffusers": "vbench_macro_mean_16",
    "hunyuanvideo_tuxemons": "vbench_macro_mean_16",
    "hunyuan_video_fp8": "vbench_16dim_macro_mean_15fixture_proxy17f",
    "hunyuan_video15_480p_t2v": "vbench_16d_macro_mean_b1_15prompt_49frame_proxy",
    "hunyuan_video15_lightx2v_distill": "vbench_macro_mean_16_proxy_81f_1of5",
    "hunyuan_video15_rapid_aio": "vbench_macro_mean_16",
    "hyv_reward": "vbench_macro_mean_16",
    "krea_realtime_video": "vbench_macro_mean_16",
    "krea_realtime_video_fp8": "vbench_macro_mean_16",
    "ghibli_zeroscope_motiondirector": "vbench_macro_mean_16",
    "lightx2v_wan21_causvid": "vbench_macro_mean_16",
    "lightx2v_wan21_cfg_distill": "vbench_macro_mean_16",
    "linum_v2_720p": "vbench_macro_mean_16",
    "ltx_2_19b": "vbench_macro_mean_16",
    "ltx_video_097_dev": "vbench_macro_mean_16",
    "ltx23_distilled_nvfp4": "vbench_macro_mean_16_proxy_15prompts_1video_each",
    "ltx23_dev_fp8": "vbench_macro_mean_16dims_T2V_proxy_15prompts_121f_960x544_15step",
    "ltx23_mlx_fp16_cuda": "vbench_macro_mean_16",
    "ltx23_mlx_q4_cuda": "vbench_macro_mean_16",
    "dcm_hunyuan": "vbench_macro_mean_16",
    "hiar": "vbench_macro_mean_16",
    "mochi_1_transformer_42": "vbench_macro_mean_16",
    "motif_video_2b": "vbench_macro_mean_16",
    "motif_video_2b_q5_k_m": "vbench_macro_mean_16",
    "ltx23_transition_lora": "vbench_macro_mean_16dims_T2V_proxy_15prompts_25f_576x320_8step",
    "ltx23_vr_outpaint": "vbench_macro_mean_16_proxy",
    "longlive_rag": "vbench_macro_mean_16",
    "ltx2_camera_jib_down": "vbench_macro_mean_16",
    "ltx2_clay_stop_motion": "vbench_macro_mean_16",
    "hunyuan_video_t2v_q4_k_m": "vbench_macro_mean_16",
    "ltx2_fluid_burst": "vbench_macro_mean_16",
    "scrappy_pixar_toon": "vbench_macro_mean_16_proxy_17f_576x320_15fixtures",
    "ltx2_deepzoom": "vbench_t2v_macro_mean_16_15prompt_proxy",
    "wan22_ti2v_5b": "vbench_macro_mean_16",
    "wan22_ti2v_5b_native": "vbench_macro_mean_16",
    "wan22_ti2v_5b_q6_k": "vbench_macro_mean_16",
    "joyai_echo_native": "vbench16_visual_macro_mean_15_t2av_proxy",
    "turbowan21_14b_480p": "vbench_macro_mean_16",
    "turbowan21_14b_720p": "vbench_macro_mean_16",
    "turbowan21_13b_480p": "vbench_macro_mean_16",
    "joyai_echo_gguf": "vbench_16d_macro_mean_b1_15prompt_proxy",
    "joyai_echo_surgical": "vbench_16d_macro_mean_b1_15prompt_proxy",
    "quantstack_ltx2_dev_q8": "vbench_t2av_text_prompt_proxy_macro_mean_16",
    "ltx_distilled_gguf": "vbench_macro_mean_16",
    "ltx_video_0_9_1": "vbench_macro_mean_16",
    "musev": "vbench_macro_mean_16",
    "ltxv_wallace_gromit": "vbench_macro_mean_16_41f_proxy",
    "moviigen_1_1_q4_k_m": "vbench_macro_mean_16_proxy_81f_1of5",
    "openvid_stdit": "vbench_t2v_macro_mean_16_b1_15proxy",
    "memflow": "vbench_t2v_macro_mean_16_15prompt_proxy",
    "mobilewan": "vbench_macro_mean_16",
    "open_sora_plan_v13": "vbench_macro_mean_16_proxy_33f_1of5",
    "opensora_v2": "vbench_macro_mean_16",
    "causal_forcing": "vbench_macro_mean_16",
    "phymotion_causal_forcing": "vbench_macro_mean_16",
    "potat1": "vbench_macro_mean_16",
    "raven": "vbench_macro_mean_16",
    "pyramid_flow_miniflux": "vbench_macro_mean_16",
    "pyramid_flow_sd3": "vbench_macro_mean_16",
    "remade_eye_close_up": "vbench_t2v_macro_mean_16_15prompt_proxy",
    "remade_pixar": "vbench_t2v_macro_mean_16_15prompt_proxy",
    "sana_video_2b_480p": "vbench_macro_mean_16",
    "scaled_ltxv_fp16": "VBench16D macro mean (97 frames, 1/5 sample per prompt proxy)",
    "self_gradient_forcing": "vbench_macro_mean_16",
    "spectro_2b": "vbench_t2v_macro_mean_16_15prompt_proxy",
    "sulphur_2_distill_mlx_q4": "vbench_macro_mean_16_proxy_49f_1of5",
    "text2video_zero_avatar": "vbench_macro_mean_16",
    "text2video_zero_arcane": "vbench_macro_mean_16",
    "tuneavideo_df_bear_guitar": "vbench_macro_mean_16",
    "unsloth_ltx2_dev_q4": "vbench_t2av_text_prompt_proxy_macro_mean_16",
    "vantage_ltx2_dev_q4": "vbench_t2av_macro_mean_16_15prompt_proxy",
    "vantage_ltx23_dev_q4": "vbench_t2av_macro_mean_16_15prompt_proxy",
    "vdo_animov_512x": "vbench_macro_mean_16",
    "t2v_turbo_vc2": "vbench_macro_mean_16",
    "videocrafter2": "vbench_macro_mean_16",
    "wan21_fun_1_3b_inp": "vbench_macro_mean_16",
    "wan21_fun_reward_loras": "vbench_macro_mean_16",
    "wan21_fun_v11_1_3b_control_camera": "vbench_macro_mean_16",
    "wan21_fun_v11_14b_control": "vbench_macro_mean_16",
    "wan21_longcat_step1000": "vbench_macro_mean_16",
    "wan21_longcat_step1500": "vbench_macro_mean_16",
    "wan21_longcat_step500": "vbench_macro_mean_16",
    "wan21_t2v_1_3b_f16_gguf": "vbench_macro_mean_16",
    "wan21_t2v_fusionx_q6_k": "vbench_macro_mean_16",
    "wan21_t2v_lightx2v_distill": "vbench_macro_mean_16",
    "wan21_vace_q6_k": "vbench_macro_mean_16",
    "followcam_redmond_wan": "vbench_macro_mean_16",
    "wan22_kinestasis_lora": "vbench_macro_mean_16",
    "wan22_scat_t2v": "vbench_macro_mean_16d_proxy_15x1",
    "wan22_t2v_a14b": "vbench_macro_mean_16",
    "wan22_t2v_a14b_q4_k_m": "vbench_macro_mean_16",
    "wan22_t2v_a14b_native": "vbench_macro_mean_16",
    "wan22_unifiedreward_flex": "vbench_macro_mean_16",
    "wan22_vace_fun_a14b": "vbench_macro_mean_16",
    "zai_cogvideox_2b": "vbench_macro_mean_16",
    "zai_cogvideox_5b": "vbench_macro_mean_16",
}


def write_krea_fp8_requests(output, score_only):
    rows = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    rows[10] = {
        "fixture_id": "vbench-15-010-alt643",
        "source_index": 643,
        "prompt": (
            "A boat sailing leisurely along the Seine River with the Eiffel Tower "
            "in background, in super slow motion"
        ),
        "seed": 52,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "fixtures.json").write_text(json.dumps(rows, indent=2) + "\n")
    if not score_only:
        with (output / "requests.jsonl").open("w") as stream:
            for row in rows:
                request = {
                    "prompt": row["prompt"],
                    "seed": row["seed"],
                    "output": f"/outputs/videos/{row['fixture_id']}.mp4",
                }
                stream.write(json.dumps(request) + "\n")


def evaluate_variant(model, output, score_only, variant=None):
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    cpu_score = model in {
        "animegen_t2v",
        "damo_text_to_video",
        "skyreels_v2_df_14b_540p_native",
        "skyreels_v2_df_14b_720p_native",
        "skyreels_v2_t2v_14b_720p_native",
        "skyreels_v2_t2v_14b_540p_native",
        "skyreels_v2_df_1_3b_540p_native",
        "aidealab_videojp",
        "amd_hummingbird_t2v",
        "alice_t2v_14b_moe",
        "animatediff_lightning_8step",
        "animatediff_lora_pan_left",
        "animatediff_lora_pan_right",
        "animatediff_lora_tilt_down",
        "animatediff_lora_zoom_in",
        "animatediff_lora_zoom_out",
        "animatediff_motion_v14",
        "animatediff_motion_v15_2",
        "animatediff_motion_v15_3",
        "bernini_r_1_3b",
        "bernini_r_1_3b_diffusers",
        "bernini_r_gguf_q4_k_m",
        "bernini_r_lightx2v_4step",
        "bernini_r_mlx_bf16",
        "boreal_hl_v1",
        "calcuis_hunyuan_video_gguf",
        "calcuis_mochi_fp8",
        "candle_ltx_video_098_2b",
        "causal_forcing",
        "causvid",
        "cinescale_1_3b",
        "cogvideox_disney_3000",
        "cogvideox_disney_4000",
        "contentv_8b",
        "davinci_magihuman_fp8",
        "echoshot",
        "fakevace_22",
        "fancyvideo",
        "fast_hunyuan_q4_0",
        "fastmochi_nf4",
        "fastwan_qad_1_3b_sa2",
        "moviigen_1_1_q4_k_m",
        "followcam_redmond_wan",
        "wan22_kinestasis_lora",
        "wan22_scat_t2v",
        "wan21_vace_q6_k",
        "wan22_t2v_a14b_q4_k_m",
        "helios_mid",
        "hunyuan_cartoon_lora",
        "hunyuan_musubi_heygen_6",
        "hunyuan_video_anime_shots",
        "hunyuan_video_diffusers",
        "hunyuanvideo_tuxemons",
        "hunyuan_video_fp8",
        "hunyuan_video_t2v_q4_k_m",
        "hunyuan_video15_480p_t2v",
        "hunyuan_video15_rapid_aio",
        "hyv_reward",
        "infinite_zoom_mochi",
        "llm_grounded_video_diffusion",
        "ghibli_zeroscope_motiondirector",
        "lightx2v_wan21_causvid",
        "lightx2v_wan21_cfg_distill",
        "linum_v2_720p",
        "long_animatediff",
        "krea_realtime_video",
        "krea_realtime_video_fp8",
        "ltx_2_19b",
        "ltx_video_091",
        "ltx_video_097_dev",
        "ltx23_90s_animation",
        "ltx23_distilled_nvfp4",
        "ltx23_dev_fp8",
        "ltx23_dev_gguf",
        "ltx23_fantasy_realism",
        "ltx23_mlx_fp16_cuda",
        "ltx23_pixar_toon",
        "ltx23_post_apocalyptic",
        "ltx23_quants",
        "ltx23_transition_lora",
        "ltx23_vr_outpaint",
        "ltx2_camera_dolly_left",
        "ltx2_camera_jib_down",
        "ltx2_clay_stop_motion",
        "ltx2_fluid_burst",
        "scrappy_pixar_toon",
        "ltx2_deepzoom",
        "wan22_ti2v_5b",
        "wan22_ti2v_5b_native",
        "wan22_ti2v_5b_q6_k",
        "joyai_echo_native",
        "turbowan21_14b_480p",
        "turbowan21_14b_720p",
        "turbowan21_13b_480p",
        "joyai_echo_gguf",
        "joyai_echo_surgical",
        "quantstack_ltx2_dev_q8",
        "remade_animal_documentary",
        "remade_cyberpunk",
        "remade_doom_fps",
        "remade_fire",
        "remade_zoom_call",
        "remade_pov_driving",
        "remade_abandoned_places",
        "flow_oil_wan14b",
        "remade_eye_close_up",
        "remade_pixar",
        "remade_vintage_vhs",
        "ltxv_arcane_style",
        "mobilewan",
        "mochi_1_preview",
        "modelscope_text_to_video_legacy",
        "dcm_hunyuan",
        "hiar",
        "mochi_1_transformer_42",
        "mochi_lora_dissolve",
        "motif_video_2b",
        "motif_video_2b_q5_k_m",
        "motion_consistency_model",
        "musev",
        "nvidia_wan22_t2v_a14b_nvfp4",
        "open_sora_plan_v13",
        "opensora_v2",
        "potat1",
        "raven",
        "pyramid_flow_miniflux",
        "pyramid_flow_sd3",
        "rolling_forcing",
        "sana_video_2b_480p",
        "longlive2_5b",
        "shotstream",
        "scaled_ltxv_fp16",
        "self_gradient_forcing",
        "show_1_base",
        "show_1_sr1",
        "show_1_sr2",
        "spectro_2b",
        "sulphur_2_distill_mlx_q4",
        "temporal_diff",
        "text2video_zero_avatar",
        "tuneavideo_df_bear_guitar",
        "tuneavideo_redshift_man_skiing",
        "ultrawan_1k",
        "ursa_06b_fsq320",
        "ursa_17b_fsq320",
        "unsloth_ltx2_dev_q4",
        "vantage_ltx2_dev_q4",
        "vantage_ltx23_dev_q4",
        "vdo_animov_512x",
        "t2v_turbo_vc2",
        "videocrafter2",
        "wan14b_t2v_fusionix_fp16",
        "wan22_t2v_a14b",
        "wan22_t2v_a14b_q3_k_s",
        "wan21_fun_reward_loras",
        "wan21_fun_v11_1_3b_control_camera",
        "wan21_lightx2v_t2v_14b",
        "wan21_longcat_step1000",
        "wan21_longcat_step1500",
        "wan21_longcat_step500",
        "wan21_native_t2v_1_3b",
        "wan_1_3b_exp_e14",
        "wan_alpha_comfy",
        "wan_flat_color_v2",
        "wan21_t2v_1_3b_f16_gguf",
        "wan21_t2v_1_3b_q4_0",
        "wan22_fun_a14b_reward_loras",
        "wan22_t2v_a14b_native",
        "wan22_unifiedreward_flex",
        "wan22_vace_fun_a14b",
        "zai_cogvideox_2b",
        "zai_cogvideox_5b",
    }
    wan = model == "wan21_t2v_1_3b"
    framewise_background = (
        wan
        or model in METRICS
        or model
        in {"remade_animal_documentary", "remade_cyberpunk", "remade_zoom_call"}
    )
    options = {}
    if model in {
        "bernini_r_mlx_int4",
        "llm_grounded_video_diffusion",
        "mobilewan",
        "remade_abandoned_places",
        "remade_animal_documentary",
        "remade_cyberpunk",
        "remade_doom_fps",
        "remade_fire",
        "remade_zoom_call",
        "remade_pov_driving",
        "zai_cogvideox_15_5b",
    }:
        config = ROOT / "tianyi/models" / model / "config.json"
        options = json.loads(config.read_text())
    if model == "flow_oil_wan14b":
        options["vbench_metric"] = (
            "vbench_macro_mean_16dims_T2V_proxy_15prompts_9f_832x480_12step"
        )
    metric = options.get("vbench_metric", METRICS.get(model))
    cpu_score = cpu_score or options.get("vbench_score_device") == "cpu"
    if model == "krea_realtime_video_fp8":
        write_krea_fp8_requests(output, score_only)
    if not score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / model / "run.sh"
        prompts = None
        if wan:
            prompts = json.loads(
                Path(__file__).with_name("wan21_expanded_prompts.json").read_text()
            )
        initial_noise_dir = None
        if model in {"cogvideox_disney_4000", "zai_cogvideox_15_5b"}:
            if not (output / "a100-noise").is_dir():
                raise FileNotFoundError(
                    f"Capture the A100 initial noise in {output / 'a100-noise'}"
                )
            initial_noise_dir = "/outputs/a100-noise"
        if model != "krea_realtime_video_fp8":
            write_requests(
                output, options, prompts=prompts, initial_noise_dir=initial_noise_dir
            )
        if model == "flow_oil_wan14b":
            # The first two seeds use uncached T5 in a separate process group.
            rows = (output / "requests.jsonl").read_text().splitlines(keepends=True)
            for name, batch in (("first", rows[:2]), ("remaining", rows[2:])):
                (output / f"{name}.jsonl").write_text("".join(batch))
                subprocess.run(
                    [launcher, "--requests", f"/outputs/{name}.jsonl"],
                    env=env,
                    check=True,
                )
        elif model in {
            "hunyuan_video_t2v_q4_k_m",
            "hunyuanvideo_tuxemons",
            "ltx2_fluid_burst",
            "ltx_video_097_dev",
            "scrappy_pixar_toon",
            "sulphur_2_distilled_fp8",
        }:
            for line in (output / "requests.jsonl").read_text().splitlines():
                request = json.loads(line)
                subprocess.run(
                    [
                        launcher,
                        "--prompt",
                        request["prompt"],
                        "--seed",
                        str(request["seed"]),
                        "--output",
                        request["output"],
                    ],
                    env=env,
                    check=True,
                )
        else:
            subprocess.run(
                [
                    launcher,
                    *(("--variant", variant) if variant is not None else ()),
                    "--requests",
                    "/outputs/requests.jsonl",
                ],
                env=env,
                check=True,
            )

    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    if model in {"fastwan_qad_1_3b_sa2", "ltx23_distilled_nvfp4"}:
        env["TIANYI_MUXI_OMP_NUM_THREADS"] = "6"
    elif model in (
        "candle_ltx_video_098_2b",
        "fast_hunyuan_q4_0",
        "fastmochi_nf4",
        "hunyuan_video_fp8",
        "hunyuanvideo_tuxemons",
        "hunyuan_video_t2v_q4_k_m",
        "ltx_video_097_dev",
        "motif_video_2b_q5_k_m",
        "opensora_v2",
        "potat1",
        "raven",
        "sana_video_2b_480p",
        "self_gradient_forcing",
        "animegen_t2v",
        "tuneavideo_redshift_man_skiing",
        "vantage_ltx2_dev_q4",
        "turbowan21_14b_480p",
        "turbowan21_14b_720p",
        "skyreels_v2_t2v_14b_720p_native",
        "skyreels_v2_t2v_14b_540p_native",
        "skyreels_v2_df_14b_720p_native",
        "wan21_t2v_1_3b_f16_gguf",
        "wan22_t2v_a14b_native",
        "wan22_ti2v_5b_native",
        "wan22_unifiedreward_flex",
    ):
        env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    if dimensions := options.get("vbench_assigned_dimensions"):
        subprocess.run(
            [
                ROOT / "scripts/run_muxic500.sh",
                "--cpu",
                "-m",
                "evaluation.vbench_t2v._assigned_score_MUXIC500",
                "--device",
                "cpu",
                "--expected-frames",
                str(FRAMES[model]),
                "--metric-name",
                options["vbench_metric"],
                "--assigned-dimensions",
                *dimensions,
            ],
            env=env,
            check=True,
        )
        return
    fixtures = []
    if model == "krea_realtime_video_fp8":
        fixtures = ["--fixtures", "/outputs/fixtures.json"]
    elif count := options.get("vbench_sample_count"):
        fixtures = [
            "--fixtures",
            f"/workspace/evaluation/vbench_t2v/fixtures{count}.json",
        ]
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if cpu_score else []),
            "-m",
            "evaluation.vbench_t2v._score_MUXIC500",
            *fixtures,
            "--expected-frames",
            str(FRAMES[model]),
            *(["--device", "cpu"] if cpu_score else []),
            *(["--framewise-background"] if framewise_background else []),
            *(["--exclude-color"] if model == "echoshot" else []),
            *(["--grit-device", "cpu"] if model == "nava" else []),
            *(
                ["--scene-device", "cpu"]
                if model in {"kool_cogvideox_2b", "magictime"}
                else []
            ),
            *(["--metric-name", metric] if metric else []),
        ],
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=FRAMES)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    count = 50 if args.model == "mobilewan" else 15
    output = (
        args.output_dir or ROOT / "outputs" / args.model / f"vbench-t2v{count}-muxic500"
    )
    if args.model not in {"cogvideox_fun_v11_reward_loras", "hyv_reward"}:
        evaluate_variant(args.model, output, args.score_only)
        return

    config = ROOT / "tianyi/models" / args.model / "config.json"
    options = json.loads(config.read_text())
    variants = options["vbench_variants"]
    scores = {}
    for variant in variants:
        directory = output / variant
        evaluate_variant(args.model, directory, args.score_only, variant)
        metrics = json.loads((directory / "vbench_metrics.json").read_text())
        scores[variant] = metrics["vbench_macro_mean_16"]
    if not options.get("vbench_merge_variants", True):
        return
    result = {
        "variant_macro_means": scores,
        "mean_of_variant_macros": sum(scores.values()) / len(scores),
    }
    (output / "vbench_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
