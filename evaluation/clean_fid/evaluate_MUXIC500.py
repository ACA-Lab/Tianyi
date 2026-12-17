"""Evaluate MetaX C500 generation with the frozen Clean-FID references."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "cfm_cifar10_32",
            "ctm_lsun_bedroom",
            "ddpm_anime_faces_64",
            "ddpm_cifar10_demo",
            "ddpm_colage",
            "ddpo_aesthetic_celebahq",
            "diffusion_aurora_256",
            "facegen_v1",
            "fastgan_anime_face",
            "fastgan_painting",
            "gi_fastgan",
            "google_ddpm_bedroom",
            "google_ddpm_cat",
            "google_ddpm_celebahq",
            "google_ddpm_church",
            "google_ddpm_cifar10",
            "google_ddpm_ema_bedroom",
            "google_ddpm_ema_cat",
            "google_ddpm_ema_celebahq",
            "google_ddpm_ema_church",
            "huggan_stylegan_cat",
            "jit_h_32",
            "latent_32_ga8",
            "modern_architecture_32",
            "ncsnpp_bedroom",
            "ncsnpp_church",
            "ncsnpp_ffhq_1024",
            "pixel_art_jrpg_background",
            "r3gan_imagenet32",
            "r3gan_imagenet64",
            "scoresdeve_ema_celeba_hq_mask64",
            "sd_aurora_128",
            "sd_class_pokemon_32",
            "sd_class_pokemon_64",
            "shoe_generator",
            "vec2face",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "clean_fid_muxic500"
    config = Path("tianyi/models") / args.model / "config.json"
    protocol = json.loads((ROOT / config).read_text())["evaluation"]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [
                launcher,
                "--seed",
                "42",
                "--count",
                str(protocol.get("generated_count", 100)),
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    scorer_paths = [
        "/opt/tianyi/clean-fid",
        "/opt/tianyi/wam",
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    ]
    if args.model in (
        "facegen_v1",
        "gi_fastgan",
        "jit_h_32",
        "ncsnpp_ffhq_1024",
        "vec2face",
    ):
        # Keep the Pillow 11.3 preprocessing used by the accepted C500 run.
        scorer_paths[0], scorer_paths[1] = scorer_paths[1], scorer_paths[0]
    if protocol["reference"] in (
        "cifar10_test",
        "commons_aurora",
        "ffhq_trainval70k",
        "hf_parquet_rgb",
        "imdb_v2",
        "inaturalist_cats",
        "lsun_validation",
    ):
        scorer_paths[:0] = [
            "/opt/tianyi/hairfastgan/deps",
            "/opt/tianyi/michelangelo/deps",
        ]
    if protocol["reference"] == "imagenet_golden_retriever_256":
        scorer_paths.insert(0, "/opt/tianyi/benchmark-data")
    if protocol["reference"] == "imdb_v2":
        scorer_paths.insert(0, "/opt/tianyi/imdb2/deps")
    env["TIANYI_MUXI_PYTHONPATH"] = ":".join(scorer_paths)
    command = [ROOT / "scripts/run_muxic500.sh"]
    if protocol.get("device", "cpu") == "cpu":
        command.append("--cpu")
    subprocess.run(
        [*command, "-m", "evaluation.clean_fid._score", config],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
