"""Generate and score the frozen VBench T2V prompts on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIMES = {
    "aidealab_videojp": "--vbench-t2v-videojp",
    "allegro": "--vbench-t2v-eight-threads",
    "allegro_t2v_40x720p": "--vbench-cpu",
    "amd_hummingbird_t2v": "--vbench-t2v",
    "alice_t2v_14b_moe": "--vbench-t2v-native-warp",
    "animegen_t2v": "--vbench-cpu",
    "animegen_t2v_q6_k": "--vbench-t2v",
    "animov_0_1_1": "--vbench-cpu",
    "animov_512x": "--vbench-cpu",
    "anyflow_far_wan_13b": "--vbench-cpu",
    "anyflow_far_wan_14b": "--vbench-t2v",
    "anyflow_wan_13b": "--vbench-cpu",
    "anyflow_wan_14b": "--vbench-t2v",
    "animate_lcm": "--vbench-cpu",
    "animatediff_lightning_8step": "--vbench-cpu",
    "animatediff_lora_pan_left": "--vbench-t2v",
    "animatediff_lora_pan_right": "--vbench-cpu",
    "animatediff_lora_tilt_down": "--vbench-cpu",
    "animatediff_lora_v1_5_3": "--vbench-cpu",
    "animatediff_lora_zoom_in": "--vbench-t2v",
    "animatediff_lora_zoom_out": "--vbench-t2v",
    "animatediff_motion_sdxl_beta": "--vbench-cpu",
    "animatediff_motion_v14": "--vbench-cpu",
    "animatediff_motion_v15": "--vbench-cpu",
    "animatediff_motion_v15_2": "--vbench-cpu",
    "animatediff_motion_v15_3": "--vbench-cpu",
    "arcane_jinx_ltx": "--vbench-cpu",
    "bernini_r_1_3b": "--vbench-t2v",
    "bernini_r_1_3b_diffusers": "--vbench-cpu",
    "bernini_r_gguf_q4_k_m": "--vbench-t2v",
    "bernini_r_lightx2v_4step": "--vbench-t2v-eight-threads",
    "bernini_r_mlx_bf16": "--vbench-cpu",
    "bernini_r_mlx_int4": "--vbench-cpu",
    "boreal_hl_v1": "--vbench-t2v",
    "calcuis_hyvid_fast_q4_0": "--vbench-t2v",
    "calcuis_hunyuan_video_gguf": "--vbench-t2v",
    "calcuis_ltxv_096_dev_f16": "--vbench-t2v",
    "calcuis_mochi_fp8": "--vbench-cpu",
    "candle_ltx_video_098_2b": "--candle-ltx-score",
    "causal_forcing": "--vbench-t2v",
    "causvid": "--vbench-t2v",
    "cinescale_1_3b": "--vbench-t2v",
    "cogvideox_disney_3000": "--vbench-cpu",
    "cogvideox_disney_4000": "--vbench-cpu",
    "cogvideox_fun_v11_reward_loras": "--vbench-cpu",
    "cogvideox_fun_v15_5b_inp": "--vbench-cpu",
    "cogvideox_fun_v15_hps21": "--vbench-t2v",
    "contentv_8b": "--vbench-t2v-no-fallback",
    "damo_text_to_video": "--vbench-t2v",
    "crush_smol_v0": "--vbench-cpu",
    "davinci_magihuman_fp8": "--vbench-t2v",
    "dcm_hunyuan": "--vbench-cpu",
    "drex_potat1": "--vbench-cpu",
    "echoshot": "--vbench-t2v",
    "fable5_ltx": "--vbench-t2v",
    "fakevace_22_fp32_conv": "--vbench-t2v",
    "fancyvideo": "--vbench-cpu",
    "fastmochi_nf4": "--vbench-cpu",
    "fastwan21_t2v_1_3b": "--vbench-cpu",
    "fastwan22_ti2v_5b_fullattn": "--vbench-cpu",
    "fastwan_qad_1_3b": "--vbench-cpu",
    "fastwan_qad_1_3b_sa2": "--vbench-t2v-single-thread",
    "fast_hunyuan": "--vbench-t2v",
    "fast_hunyuan_q4_0": "--vbench-t2v",
    "followcam_redmond_wan": "--vbench-cpu",
    "ghibli_zeroscope_motiondirector": "--vbench-cpu",
    "helios_base": "--vbench-cpu",
    "helios_distilled": "--vbench-cpu",
    "helios_mid": "--vbench-cpu",
    "hiar": "--vbench-cpu",
    "hotshot_xl": "--vbench-cpu",
    "hunyuan_cartoon_lora": "--vbench-cpu",
    "hunyuan_musubi_heygen_6": "--vbench-cpu",
    "hunyuan_video15_480p_t2v": "--vbench-t2v-native-warp",
    "hunyuan_video15_lightx2v_distill": "--vbench-t2v",
    "hunyuan_video15_rapid_aio": "--vbench-cpu",
    "hunyuan_video_anime_shots": "--vbench-cpu",
    "hunyuan_video_t2v_q4_k_m": "--vbench-t2v",
    "hunyuan_video_diffusers": "--vbench-t2v",
    "hunyuan_video_fp8": "--vbench-cpu",
    "hy_omniweaving_hlwq_q5": "--vbench-t2v",
    "hyv_reward": "--vbench-t2v-no-fallback",
    "hunyuanvideo_tuxemons": "--vbench-t2v-native-amt",
    "infinite_zoom_mochi": "--vbench-cpu",
    "joyai_echo_gguf": "--vbench-cpu",
    "joyai_echo_native": "--vbench-t2v-native-amt",
    "joyai_echo_surgical": "--vbench-t2v",
    "kairos_pretrained_480p": "--vbench-cpu",
    "kairos_robot_distilled_480p": "--vbench-t2v-native-warp",
    "kool_cogvideox_2b": "--vbench-t2v",
    "krea_realtime_video": "--vbench-t2v",
    "krea_realtime_video_fp8": "--vbench-t2v-native-amt",
    "lightx2v_wan21_causvid": "--vbench-cpu",
    "lightx2v_wan21_cfg_distill": "--vbench-t2v",
    "lingbot_30b_a3b_gguf": "--vbench-cpu",
    "llm_grounded_video_diffusion": "--vbench-cpu",
    "long_animatediff": "--vbench-cpu",
    "linum_v2_720p": "--vbench-t2v-eight-threads",
    "longcat_video": "--vbench-t2v-clip",
    "longlive2_5b": "--vbench-t2v",
    "longlive_rag": "--vbench-cpu",
    "ltx_video_0_9_1": "--vbench-cpu",
    "ltx_video_091": "--vbench-cpu",
    "ltx_video_095": "--vbench-cpu",
    "ltx_video_097_dev": "--vbench-cpu",
    "ltx_video_097_distilled": "--vbench-cpu",
    "ltx23_90s_animation": "--vbench-cpu",
    "ltx23_dev_fp8": "--vbench-cpu",
    "ltx23_dev_gguf": "--vbench-t2v",
    "ltx23_distilled_nvfp4": "--vbench-t2v",
    "ltx23_claymation": "--vbench-cpu",
    "ltx23_crt_animation": "--vbench-cpu",
    "ltx23_fantasy_realism": "--vbench-cpu",
    "ltx23_mlx_fp16_cuda": "--vbench-cpu",
    "ltx23_pixar_toon": "--vbench-cpu",
    "ltx23_post_apocalyptic": "--vbench-t2v",
    "ltx23_product_commercial": "--vbench-cpu",
    "ltx23_quants": "--vbench-t2v",
    "ltx23_soft_enhance": "--vbench-cpu",
    "ltx23_transition_lora": "--vbench-t2v",
    "ltx23_vr_outpaint": "--vbench-t2v",
    "ltx_2_19b": "--vbench-t2v",
    "ltx2_camera_dolly_left": "--vbench-t2v",
    "ltx2_camera_dolly_right": "--vbench-t2v",
    "ltx2_camera_jib_down": "--vbench-t2v",
    "ltx2_camera_static": "--vbench-t2v",
    "ltx2_clay_stop_motion": "--vbench-cpu",
    "ltx2_deepzoom": "--vbench-cpu",
    "ltx2_fluid_burst": "--vbench-t2v",
    "ltx_distilled_gguf": "--vbench-t2v",
    "ltxv_arcane_style": "--vbench-cpu",
    "ltxv_wallace_gromit": "--vbench-t2v",
    "lumina_video": "--vbench-t2v-native-amt",
    "magictime": "--vbench-t2v",
    "memflow": "--vbench-t2v",
    "minisora_dmlab": "--vbench-t2v-no-fallback",
    "mobilewan_3step": "--vbench-t2v",
    "mochi_1_preview": "--vbench-cpu",
    "mochi_1_transformer_42": "--vbench-cpu",
    "mochi_lora_dissolve": "--vbench-cpu",
    "moviigen_1_1": "--vbench-t2v",
    "moviigen_1_1_q4_k_m": "--vbench-t2v",
    "modelscope_damo_t2v_native": "--vbench-cpu",
    "modelscope_text_to_video": "--vbench-cpu",
    "modelscope_text_to_video_legacy": "--vbench-cpu",
    "motif_video_2b": "--vbench-t2v-native-amt",
    "motif_video_2b_q5_k_m": "--vbench-t2v-no-fallback",
    "motion_consistency_model": "--vbench-t2v-no-fallback",
    "musev": "--vbench-t2v-no-fallback",
    "nava": "--vbench-t2v",
    "nova_d48w1024_osp480": "--vbench-t2v",
    "nvidia_wan22_t2v_a14b_fp8": "--vbench-t2v-no-fallback",
    "nvidia_wan22_t2v_a14b_nvfp4": "--vbench-t2v-no-fallback",
    "open_sora_plan_v13": "--vbench-t2v-eight-threads",
    "opensora_v2": "--vbench-t2v-no-fallback",
    "openvid_stdit": "--vbench-t2v-native-warp",
    "phymotion_causal_forcing": "--vbench-cpu",
    "potat1": "--vbench-cpu",
    "pyramid_flow_miniflux": "--vbench-cpu",
    "pyramid_flow_sd3": "--vbench-cpu",
    "quantstack_ltx2_dev_q8": "--vbench-cpu",
    "raven": "--vbench-t2v-eight-threads",
    "remade_abandoned_places": "--vbench-t2v-eight-threads",
    "remade_cyberpunk": "--vbench-t2v",
    "remade_animal_documentary": "--vbench-t2v",
    "remade_doom_fps": "--vbench-t2v",
    "remade_fire": "--vbench-cpu",
    "remade_lego": "--vbench-cpu",
    "remade_pixar": "--vbench-cpu",
    "remade_tsunami": "--vbench-t2v",
    "rolling_forcing": "--vbench-t2v-no-fallback",
    "sana_video_2b_480p": "--vbench-cpu",
    "sana_video_2b_480p_native": "--vbench-cpu",
    "sana_video_2b_720p": "--vbench-t2v",
    "sana_video_2b_720p_native": "--vbench-cpu",
    "scaled_ltxv_fp16": "--vbench-t2v-two-threads",
    "scrappy_pixar_toon": "--vbench-cpu",
    "self_forcing_dmd": "--vbench-cpu",
    "shine_shuttle_v1": "--vbench-t2v",
    "shotstream": "--vbench-t2v",
    "spectro_2b": "--vbench-t2v",
    "t2v_sketch_checkpoint": "--vbench-cpu",
    "t2v_turbo_ms": "--vbench-cpu",
    "t2v_turbo_vc2": "--vbench-cpu",
    "show_1_base": "--vbench-t2v",
    "show_1_sr1": "--vbench-t2v",
    "show_1_sr2": "--vbench-t2v",
    "skyreels_v1_hunyuan_t2v": "--vbench-cpu",
    "skyreels_v2_t2v_14b_720p": "--vbench-t2v",
    "skyreels_v2_t2v_540p_q4_k_m": "--vbench-t2v",
    "skyreels_v2_df_14b_540p": "--vbench-t2v",
    "skyreels_v2_df_1_3b_540p_native": "--vbench-t2v",
    "stepvideo_t2v": "--vbench-cpu",
    "abiray_sulphur_2_q4_k_m": "--vbench-cpu",
    "sulphur_2_q4_k_m": "--vbench-cpu",
    "sulphur_2_base": "--vbench-t2v",
    "sulphur_2_distilled_fp8": "--vbench-cpu",
    "trackdiffusion_ytvis": "--vbench-cpu",
    "temporal_diff": "--vbench-cpu",
    "text2video_zero_anime": "--vbench-cpu",
    "text2video_zero_arcane": "--vbench-cpu",
    "text2video_zero_avatar": "--vbench-cpu",
    "text2video_zero_gta5": "--vbench-cpu",
    "thudm_cogvideox_2b": "--vbench-cpu",
    "transpixar": "--vbench-cpu",
    "tuneavideko_disney": "--vbench-cpu",
    "tuneavideo_bear_guitar": "--vbench-cpu",
    "tuneavideo_df_bear_guitar": "--vbench-cpu",
    "tuneavideo_redshift_man_skiing": "--vbench-cpu",
    "turbowan21_13b_480p": "--vbench-t2v",
    "turbowan21_14b_480p": "--vbench-t2v",
    "turbowan21_14b_720p": "--vbench-cpu",
    "unsloth_ltx2_dev_q4": "--vbench-cpu",
    "ursa_06b_fsq320": "--vbench-cpu",
    "ursa_17b_fsq320": "--vbench-cpu",
    "vantage_ltx2_dev_q4": "--vbench-cpu",
    "vantage_ltx23_dev_q4": "--vbench-cpu",
    "vdo_animov_512x": "--vbench-cpu",
    "vdo_hotshot_xl": "--vbench-cpu",
    "videocrafter2": "--vbench-cpu",
    "wan13b_causvid_musubi": "--vbench-t2v-eight-threads",
    "wan21_fun_reward_loras": "--vbench-cpu",
    "wan21_fun_v11_1_3b_control": "--vbench-t2v",
    "wan21_fun_v11_1_3b_control_camera": "--vbench-cpu",
    "wan21_fun_v11_1_3b_inp": "--vbench-cpu",
    "wan21_native_t2v_1_3b": "--vbench-t2v",
    "wan21_t2v_1_3b": "--vbench-cpu",
    "wan21_t2v_1_3b_f16_gguf": "--vbench-t2v",
    "wan21_fun_14b_control": "--vbench-t2v-eight-threads",
    "wan21_fun_v11_14b_control": "--vbench-t2v-eight-threads",
    "wan21_fun_1_3b_inp": "--vbench-t2v",
    "wan21_t2v_1_3b_q4_0": "--vbench-t2v",
    "wan22_unifiedreward_flex": "--vbench-cpu",
    "wan_1_3b_exp_e14": "--vbench-cpu",
    "wan_13b_motion_helper": "--vbench-t2v",
    "wan_alpha_comfy": "--vbench-cpu",
    "wan_alpha_v2": "--vbench-cpu",
    "wan_flat_color_v2": "--vbench-cpu",
    "wan_origami_lora": "--vbench-cpu",
    "wan14b_t2v_fusionix_fp16": "--vbench-cpu",
    "wan21_t2v_14b_q3_k_m": "--vbench-t2v",
    "wan21_t2v_fusionx_q6_k": "--vbench-t2v",
    "wan21_t2v_lightx2v_distill": "--vbench-t2v",
    "wan21_vace_q6_k": "--vbench-t2v",
    "wan21_lightx2v_t2v_14b": "--vbench-t2v",
    "wan21_longcat_step1000": "--vbench-cpu",
    "wan21_longcat_step1500": "--vbench-cpu",
    "wan21_longcat_step500": "--vbench-cpu",
    "wan22_fun_a14b_reward_loras": "--vbench-cpu",
    "wan22_kinestasis_lora": "--vbench-t2v",
    "wan22_scat_t2v": "--vbench-t2v",
    "wan22_t2v_a14b": "--vbench-t2v",
    "wan22_t2v_a14b_dfloat11": "--vbench-t2v-eight-threads",
    "wan22_t2v_a14b_q3_k_s": "--vbench-t2v",
    "wan22_vace_fun_a14b": "--vbench-t2v",
    "wan22_t2v_a14b_q4_k_m": "--vbench-t2v",
    "wan22_ti2v_5b": "--vbench-cpu",
    "wan22_ti2v_5b_native": "--vbench-cpu",
    "wan22_ti2v_5b_q6_k": "--vbench-t2v",
    "zai_cogvideox_15_5b": "--vbench-t2v",
    "zai_cogvideox_2b": "--vbench-cpu",
    "zai_cogvideox_5b": "--vbench-cpu",
    "ziyaad_pyramid_flow_sd3": "--vbench-cpu",
    "zeroscope_v2_576w": "--vbench-cpu",
}
CLIP_ON_MLU = {
    "anyflow_far_wan_14b",
    "amd_hummingbird_t2v",
    "animatediff_lora_pan_left",
    "animatediff_lora_zoom_in",
    "animatediff_lora_zoom_out",
    "bernini_r_1_3b",
    "boreal_hl_v1",
    "calcuis_ltxv_096_dev_f16",
    "causal_forcing",
    "causvid",
    "cinescale_1_3b",
    "cogvideox_fun_v15_hps21",
    "davinci_magihuman_fp8",
    "echoshot",
    "fable5_ltx",
    "fakevace_22_fp32_conv",
    "fast_hunyuan_q4_0",
    "krea_realtime_video",
    "linum_v2_720p",
    "longcat_video",
    "longlive2_5b",
    "ltx23_distilled_nvfp4",
    "ltx23_post_apocalyptic",
    "ltx_2_19b",
    "ltx2_camera_dolly_left",
    "ltx2_camera_dolly_right",
    "ltx2_camera_jib_down",
    "ltx2_camera_static",
    "magictime",
    "memflow",
    "moviigen_1_1",
    "moviigen_1_1_q4_k_m",
    "nava",
    "remade_abandoned_places",
    "sana_video_2b_720p",
    "shotstream",
    "spectro_2b",
    "show_1_base",
    "show_1_sr1",
    "sulphur_2_base",
    "show_1_sr2",
    "skyreels_v2_t2v_14b_720p",
    "skyreels_v2_df_14b_540p",
    "skyreels_v2_df_1_3b_540p_native",
    "wan_13b_motion_helper",
    "wan21_lightx2v_t2v_14b",
    "wan21_native_t2v_1_3b",
    "wan21_fun_14b_control",
    "wan21_fun_v11_14b_control",
    "wan21_fun_1_3b_inp",
    "wan21_t2v_1_3b_q4_0",
    "wan21_t2v_14b_q3_k_m",
    "wan22_kinestasis_lora",
    "wan22_scat_t2v",
    "wan22_t2v_a14b",
    "wan22_t2v_a14b_q3_k_s",
    "wan22_vace_fun_a14b",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=RUNTIMES,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    shared = ROOT / "tianyi/models" / model.name
    config = {}
    for path in (shared / "config.json", model / "config.json"):
        if path.is_file():
            config.update(json.loads(path.read_text()))
    count = config.get("vbench_sample_count", 15)
    output = (
        args.output_dir or Path("outputs") / args.model
    ) / f"vbench-t2v{count}-mlu590"
    if args.model != "cogvideox_fun_v11_reward_loras":
        evaluate_variant(model, config, output)
        return

    scores = {}
    for variant in config["vbench_variants"]:
        folder = output / variant
        evaluate_variant(model, config, folder, variant=variant)
        metrics = json.loads((folder / "vbench_metrics.json").read_text())
        scores[variant] = metrics["vbench_macro_mean_16"]
    result = {
        "variant_macro_means": scores,
        "mean_of_variant_macros": sum(scores.values()) / len(scores),
    }
    (output / "vbench_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def expected_frames(model, config):
    if frames := config.get("vbench_decoded_frames"):
        return frames
    sampling = config.get("sampling", config)
    for key in ("num_frames", "frames", "frame_num", "video_length"):
        if sampling.get(key):
            return sampling[key]

    # ComfyUI stores the clip length in the empty video latent node.
    path = ROOT / "tianyi/models" / model.name / "workflow.json"
    workflow = json.loads(path.read_text())
    for node in workflow.values():
        if node["class_type"] in ("EmptyLTXVLatentVideo", "EmptyHunyuanLatentVideo"):
            return node["inputs"]["length"]
    raise ValueError(f"No video length in {path}")


def evaluate_variant(model, config, output, *, variant=None):
    count = config.get("vbench_sample_count", 15)
    fixture_file = "fixtures.json" if count == 15 else f"fixtures{count}.json"
    fixtures = json.loads(Path(__file__).with_name(fixture_file).read_text())
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    layout_file = config.get("vbench_layout_file")
    layouts = (
        json.loads(Path(__file__).with_name(layout_file).read_text())
        if layout_file
        else None
    )
    requests = []
    for row in fixtures:
        request = {
            "prompt": row["prompt"],
            "seed": row["seed"],
            "output": f"/outputs/videos/{row['fixture_id']}.mp4",
        }
        if layouts is not None:
            request["layout"] = layouts[row["fixture_id"]]
        requests.append(json.dumps(request))
    batches = {"requests.jsonl": requests}
    if model.name == "wan21_lightx2v_t2v_14b":
        # The first archived clip used its own sampler. The remaining clips
        # shared a second sampler and its generator state.
        batches = {
            "first_request.jsonl": requests[:1],
            "requests.jsonl": requests[1:],
        }
    elif model.name in {"moviigen_1_1_q4_k_m", "wan_13b_motion_helper"}:
        # Each clip started in a fresh ComfyUI process.
        batches = {
            f"clip-{i:03d}.jsonl": [request] for i, request in enumerate(requests)
        }
    for filename, batch in batches.items():
        (output / filename).write_text("\n".join(batch) + "\n")
        subprocess.run(
            [
                model / "run.sh",
                *(("--variant", variant) if variant else ()),
                "--requests",
                f"/outputs/{filename}",
            ],
            env=env,
            check=True,
        )
    if config.get("vbench_mode") == "custom_input":
        subprocess.run(
            [
                ROOT / "scripts/run_mlu590.sh",
                RUNTIMES[model.name],
                "-m",
                "evaluation.vbench_t2v._custom_score",
                "--device",
                "mlu:0",
                "--framewise-background",
            ],
            env=env,
            check=True,
        )
        return
    assigned = config.get("vbench_assigned_dimensions")
    score = [
        ROOT / "scripts/run_mlu590.sh",
        RUNTIMES[model.name],
        "-m",
        "evaluation.vbench_t2v._assigned_score"
        if assigned
        else "evaluation.vbench_t2v._score_MLU590",
        "--expected-frames",
        str(expected_frames(model, config)),
        "--metric-name",
        config.get("vbench_metric", "vbench_macro_mean_16"),
    ]
    if assigned:
        score.extend(["--device", "cpu", "--assigned-dimensions", *assigned])
        subprocess.run(score, env=env, check=True)
        return
    if count != 15:
        score.extend(["--fixtures", f"/workspace/evaluation/vbench_t2v/{fixture_file}"])
    frame_batch = config.get("vbench_background_frame_batch")
    if frame_batch is None:
        frame_batch = (
            1
            if RUNTIMES[model.name] != "--vbench-cpu" or model.name == "t2v_turbo_vc2"
            else None
        )
    if frame_batch == 1 and model.name not in {
        "kairos_robot_distilled_480p",
        "nava",
        "openvid_stdit",
        "scaled_ltxv_fp16",
        "wan13b_causvid_musubi",
    }:
        score.append("--framewise-background")
    if config.get("vbench_omit_undefined_color"):
        score.append("--omit-undefined-color")
    if model.name in CLIP_ON_MLU:
        score.append("--clip-on-mlu")
    if cpu_dimensions := config.get("vbench_cpu_dimensions"):
        score.extend(("--cpu-dimensions", *cpu_dimensions))
    if memory := config.get("vbench_amt_memory_mib"):
        env["TIANYI_VBENCH_AMT_MEMORY_MIB"] = str(memory)
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()
