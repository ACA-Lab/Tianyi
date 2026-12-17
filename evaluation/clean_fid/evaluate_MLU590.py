"""Generate images on MLU590 and compare them with their Clean-FID reference set."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED_CPU_MODELS = (
    "ddpo_aesthetic_celebahq",
    "cfm_cifar10_32",
    "ctm_lsun_bedroom",
    "ddpm_cifar10_demo",
    "ddpm_colage",
    "diffusion_aurora_256",
    "sd_aurora_128",
    "sd_class_pokemon_64",
    "sd_class_pokemon_32",
    "google_ddpm_cifar10",
    "google_ddpm_celebahq",
    "google_ddpm_bedroom",
    "google_ddpm_cat",
    "google_ddpm_church",
    "google_ddpm_ema_bedroom",
    "google_ddpm_ema_cat",
    "google_ddpm_ema_celebahq",
    "google_ddpm_ema_church",
    "huggan_stylegan_cat",
    "fastgan_anime_face",
    "fastgan_painting",
    "facegen_v1",
    "gi_fastgan",
    "shoe_generator",
    "modern_architecture_32",
    "jit_h_32",
    "ncsnpp_bedroom",
    "ncsnpp_ffhq_1024",
    "ncsnpp_church",
    "r3gan_imagenet32",
    "r3gan_imagenet64",
    "scoresdeve_ema_celeba_hq_mask64",
    "pixel_art_jrpg_background",
    "vec2face",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "pokemon_ddpm_32",
            "pokemon_ddpm_64",
            "latent_32_ga8",
            "ddpm_anime_faces_64",
            "laikadream_v1",
            "mineskin_diffusion",
            "yi_syllable_diffusion",
            *SHARED_CPU_MODELS,
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = Path("tianyi/platforms/MLU_590") / args.model
    output = args.output_dir or Path("outputs") / args.model / "clean_fid_mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / model / "run.sh",
            "--seed",
            "42",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    profile = "--clean-fid"
    scorer = "evaluation.clean_fid._score_MLU590"
    config = model / "config.json"
    score_options = []
    if args.model in ("pokemon_ddpm_32", "pokemon_ddpm_64"):
        profile = "--pool3-fid"
        scorer = "evaluation.pokemon_genix._score"
        config = Path("tianyi/models") / args.model / "config.json"
    elif args.model == "mineskin_diffusion":
        profile = "--projected-gan"
        scorer = "evaluation.minecraft_skins._score_MLU590"
        config = None
    elif args.model == "yi_syllable_diffusion":
        profile = "--clean-fid-cpu"
        scorer = "evaluation.nuosu_sil._score"
        config = Path("tianyi/models") / args.model / "config.json"
    elif args.model in SHARED_CPU_MODELS or args.model == "laikadream_v1":
        profile = "--clean-fid-cpu"
        scorer = "evaluation.clean_fid._score"
        if args.model in SHARED_CPU_MODELS:
            config = Path("tianyi/models") / args.model / "config.json"
        score_options = ["--cpu"]
        protocol = json.loads((ROOT / config).read_text())["evaluation"]
        if protocol["reference"] in (
            "wikiart_paintings",
            "imagenet_golden_retriever",
            "imagenet_golden_retriever_256",
        ):
            profile = "--clean-fid-parquet"
        threads = str(protocol.get("threads", 4))
        env.setdefault("TIANYI_CLEAN_FID_THREADS", threads)
        if "threads" in protocol:
            env.setdefault("NUMEXPR_NUM_THREADS", threads)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            profile,
            "-m",
            scorer,
            *([config] if config else []),
            *score_options,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
