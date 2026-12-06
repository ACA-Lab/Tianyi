"""Generate a Stage1 3DTopia mesh and its native turntable video."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

AUTHOR = Path("/opt/tianyi/3dtopia-stage1")
CLIP_SHA = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"


def download_model():
    checkpoint = hf_hub_download(
        repo_id="3DTopia/3DTopia",
        revision="42290b4e69239a7091a6814115a3094c0b806d96",
        filename="model.safetensors",
    )
    clip = Path(torch.hub.get_dir()) / "checkpoints/clip/ViT-L-14.pt"
    if not clip.is_file():
        clip.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/ViT-L-14.pt",
            str(clip),
            hash_prefix=CLIP_SHA,
        )
    return checkpoint, clip


def generate(prompt, seed, output, checkpoint, clip):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "assets").symlink_to(AUTHOR / "assets", target_is_directory=True)
        config = OmegaConf.load(Path(__file__).with_name("stage1.yaml"))
        config.model.params.cond_stage_config.params.version = str(clip)
        config_path = work / "stage1.yaml"
        OmegaConf.save(config, config_path)
        subprocess.run(
            [
                sys.executable,
                str(AUTHOR / "sample_stage1.py"),
                "--config",
                str(config_path),
                "--ckpt",
                checkpoint,
                "--test_folder",
                "sample",
                "--sampler",
                "ddim",
                "--steps",
                "200",
                "--cfg_scale",
                "7.5",
                "--render_res",
                "128",
                "--mcubes_res",
                "128",
                "--batch_size",
                "1",
                "--samples",
                "1",
                "--seed",
                str(seed),
                "--text",
                prompt,
            ],
            cwd=work,
            check=True,
        )
        stem = "_".join(prompt.split(" ")) + "_0_0"
        native = work / "results/stage1/sample"
        shutil.move(native / f"{stem}.ply", output / "mesh.ply")
        shutil.move(native / f"{stem}.mp4", output / "turntable.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    checkpoint, clip = download_model()
    if args.requests is not None:
        rows = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.output is None:
            parser.error("--prompt requires --output")
        rows = [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]
    for row in rows:
        generate(row["prompt"], row["seed"], Path(row["output"]), checkpoint, clip)


if __name__ == "__main__":
    main()
