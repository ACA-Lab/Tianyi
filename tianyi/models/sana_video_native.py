"""Run the author CLI with the checkpoint and settings for a SANA-Video release."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

SOURCE = Path("/opt/tianyi/sana")
GEMMA_REPO = "Efficient-Large-Model/gemma-2-2b-it"
GEMMA_REVISION = "569d9809d0c8b6722d4d31b5a77a2ec7a400650a"


def generate(prompt, seed, output, config, gemma, source_dir, launcher):
    with TemporaryDirectory(prefix="sana-video-") as directory:
        work = Path(directory)
        prompt_path = work / "prompt.txt"
        prompt_path.write_text(prompt + "\n", encoding="utf-8")
        config.update(
            txt_file=str(prompt_path),
            work_dir=str(work),
            seed=seed,
        )
        config_path = work / "inference.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                *launcher,
                source_dir / "inference_video_scripts/inference_sana_video.py",
                "--config",
                config_path,
            ],
            cwd=source_dir,
            env={**os.environ, "SANA_GEMMA_PATH": gemma},
            check=True,
        )
        (video,) = (work / "vis").rglob("*.mp4")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(video, output)


def run_cli(config_path, description, *, source_dir=SOURCE, launcher=()):
    from huggingface_hub import hf_hub_download, snapshot_download

    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/sana-video.mp4"))
    args = parser.parse_args()

    recipe = json.loads(config_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(
        (source_dir / recipe["author_config"]).read_text(encoding="utf-8")
    )
    model = hf_hub_download(**recipe["checkpoint"])
    config["model"]["load_from"] = model
    config["model_path"] = model
    vae = recipe["vae"]
    config["vae"]["vae_pretrained"] = (
        hf_hub_download(**vae) if "filename" in vae else snapshot_download(**vae)
    )
    config.update(
        recipe["sampling"], dataset="video_samples", sample_nums=1, end_index=1
    )
    gemma = snapshot_download(
        GEMMA_REPO,
        revision=GEMMA_REVISION,
        allow_patterns=["*.json", "*.model", "model-*.safetensors"],
    )
    if args.requests:
        with args.requests.open(encoding="utf-8") as requests:
            for line in requests:
                request = json.loads(line)
                generate(
                    request["prompt"],
                    request["seed"],
                    Path(request["output"]),
                    config,
                    gemma,
                    source_dir,
                    launcher,
                )
    else:
        generate(
            args.prompt, args.seed, args.output, config, gemma, source_dir, launcher
        )
