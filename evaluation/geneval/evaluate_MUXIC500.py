"""Evaluate the frozen GenEval100 prompts with MetaX C500 inference."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.geneval.evaluate import PROMPTS, ROOT, summarize, write_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "a_certain_model",
            "a_certainty",
            "absolute_reality_v1_8_1",
            "anime_pencil_diffusion",
            "animagine_xl_3_0",
            "animagine_xl_3_1",
            "anylora",
            "aniflatmix_v2",
            "anything_preservation",
            "anything_v3",
            "anything_v3_1",
            "anything_v4_5",
            "aom3_hll4_final",
            "artiwaifu_diffusion_1_0",
            "aura_flow",
            "aura_flow_v0_2",
            "aura_flow_v0_3",
            "azzy",
            "balloon_art_diffusion",
            "boogu_image_01_turbo",
            "boogu_image_01_turbo_fp8",
            "boreal_qwen_image",
            "canopus_flux_face_realism",
            "canopus_flux_ultrarealism_2",
            "city96_flux_dev_q4_k_s",
            "city96_flux_schnell_q4_k_s",
            "city96_flux_lite_8b_alpha_q4_k_s",
            "city96_qwen_image_q4_k_m",
            "clandestine_xl_1_0",
            "classic_anim_diffusion",
            "cornflower_v7",
            "common_canvas_xl_c",
            "cool_japan_diffusion_2_1_0",
            "cool_japan_diffusion_for_learning_2_0",
            "cozy_book_800",
            "counterfeit_v2_0",
            "counterfeit_v2_5",
            "cyberpunk_anime_diffusion",
            "cyberrealistic_xl",
            "cyberrealistic_v6",
            "dahi_puri",
            "dalle_3_xl_lora",
            "dgspitzer_art_diffusion",
            "disney_pixar_cartoon",
            "dreambooth_avatar",
            "dreamlike_anime_1_0",
            "dreamlike_diffusion_1_0",
            "dreamlike_photoreal_1_0",
            "dreamlike_photoreal_2_0",
            "dreamshaper_xl_1_0",
            "dreamshaper_xl_turbo",
            "dreamshaper_xl_v2_turbo",
            "dungeons_and_diffusion",
            "el_risitas",
            "el_zipang",
            "emi",
            "calcuis_hidream_i1_full_q4_k_m",
            "calcuis_lumina2_q4_k_m",
            "falai_flux2_dev_turbo_q8_0",
            "everyjourney_sdxl_0_9",
            "evt_v3",
            "ffusion_xl_base",
            "flux_cinestill",
            "flux_dev2pro",
            "flux_1_dev_abliterated",
            "flux_ghibsky_illustration",
            "flux_lumiere_alpha",
            "flux_plushy_world",
            "flux_rolls_royce_lora",
            "flux_srpo_rank128_rq",
            "fofr_flux_80s_cyberpunk",
            "future_diffusion",
            "gf_style",
            "guohua_diffusion",
            "half_illustration",
            "hasbulla",
            "hassanblend_1_4",
            "hassanblend_1_5_1_2",
            "hidream_i1_full_q4_k_m",
            "hidream_i1_fast_q4_k_m",
            "hitokomoru_diffusion_v2",
            "illustrious_xl_v1_0",
            "inkpunk_diffusion",
            "iso_cities",
            "itercomp",
            "juggernaut_x_v10",
            "juggernaut_xl_v9",
            "jwst_deep_space_diffusion",
            "kolors",
            "knollingcase",
            "ligne_claire_anime_diffusion",
            "live_arca_mix",
            "logo_finetune",
            "logo_redmond",
            "logo_redmond_v2",
            "lumina_next_sft",
            "majicmix_realistic_v6",
            "min_illust_background_diffusion",
            "mitsua_diffusion_cc0",
            "mitsua_diffusion_one",
            "nerijs_flux_dark_fantasy",
            "nitrofusion_realism",
            "openfree_flux_korea_palace",
            "openfree_flux_pierre_auguste_renoir",
            "openjourney",
            "paper_cut_diffusion",
            "paragon_v1_0",
            "photorealistic_fuen_v1",
            "plat_diffusion",
            "pixart_sigma_sdxlvae_t5",
            "plasmo_woolitize",
            "playground_v2_1024px_aesthetic",
            "poison",
            "pony_diffusion",
            "pony_diffusion_v2",
            "pony_diffusion_v4",
            "prithiv_flux_retro_pixel",
            "prithiv_flux_ton618_epic_realism",
            "prithiv_flux_ton618_tarot",
            "strangerzone_flux_animex_v2",
            "strangerzone_flux_cute_3d_kawaii",
            "strangerzone_flux_ghibli_art",
            "strangerzone_flux_midjourney_mix",
            "strangerzone_flux_midjourney_mix2",
            "strangerzone_flux_super_realism",
            "proteus_v0_4",
            "protogen_infinity",
            "protogen_v2_2",
            "protogen_x3_4",
            "protogen_x5_8",
            "qwen_image",
            "qwen_image_2512",
            "qwen_image_2512_lightning_4step",
            "qwen_image_headshotx",
            "qwen_image_realism",
            "quantstack_flux_1_krea_q4_k_m",
            "quantstack_qwen_image_q6_k",
            "raena_qwen_image",
            "realistic_vision_v1_4",
            "realistic_vision_v3_0_vae",
            "realistic_vision_v4_0_novae",
            "realistic_vision_v5_0_novae",
            "realistic_vision_v5_1_novae",
            "realistic_vision_v6_0_b1_novae",
            "realvis_xl_v1_0",
            "realvis_xl_v2_0",
            "realvis_xl_v3_0_turbo",
            "realvis_xl_v4_0",
            "realvis_xl_v5_0_lightning",
            "redshift_diffusion_768",
            "rpg_v4",
            "sammod",
            "sana_sprint_0_6b_teacher",
            "segmoe_sd_4x2_v0",
            "sdxl_anime_v52",
            "sdxl_base_0_9",
            "sdxl_dpo_turbo",
            "sdxl_lightning_4step_unet",
            "sdxl_yarn_art_style",
            "sdxs_1b",
            "sdxs_512_0_9",
            "seek_art_mega",
            "segmind_vega",
            "semix_v1_b",
            "shirataki_mix",
            "shou_xin",
            "small_stable_diffusion_v0",
            "something_v2",
            "ssd_1b",
            "ssd_1b_anime_v2",
            "stable_diffusion_3_5_large",
            "stable_diffusion_v1_4",
            "super_cereal_sdxl",
            "superhero_diffusion",
            "tencent_flux_mini",
            "timeless_diffusion",
            "toonimies_2_5d",
            "tron_legacy_diffusion",
            "valorant_diffusion",
            "vintedois_diffusion_v0_1",
            "vishu_the_cat",
            "voxel_art_diffusion",
            "waifu_diffusion",
            "waifu_diffusion_v1_3",
            "wd_1_5_beta2",
            "wd_1_5_beta3",
            "woolitize",
            "z_image",
            "z_image_fun_distill_4step",
            "z_image_turbo",
            "zipatrious_xl_v1_0b",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--full", action="store_true", help="Score all 553 prompts")
    args = parser.parse_args()
    runner = ROOT / "scripts/run_muxic500.sh"
    count = 553 if args.full else 100
    output = (
        args.output_dir or ROOT / "outputs" / args.model / f"geneval{count}_muxic500"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    prompts = subprocess.run(
        [
            runner,
            "--cpu",
            "-c",
            f"from pathlib import Path; print(Path('{PROMPTS}').read_text(), end='')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    metadata = [json.loads(line) for line in prompts.stdout.splitlines()[:count]]
    if len(metadata) != count:
        raise ValueError(
            f"Expected {count} frozen GenEval prompts, found {len(metadata)}"
        )
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        write_requests(output, metadata)
        subprocess.run(
            [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/geneval"
    results = "geneval_results.jsonl"
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.geneval._detect_MUXIC500",
            "/outputs/images",
            f"/outputs/{results}",
        ],
        env=env,
        check=True,
    )
    metrics = summarize(output / results, metadata)
    (output / "geneval_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
