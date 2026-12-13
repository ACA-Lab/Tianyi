"""Relight a game scene using five G-buffer videos and a text prompt."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

SOURCE = Path("/opt/tianyi/game-editing")
BASE = "Wan-AI/Wan2.1-T2V-1.3B"
BASE_FILES = ("Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--condition", type=Path, required=True, help="G-buffer directory"
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoint = hf_hub_download(
        "Brian9999/game-editing",
        "model.safetensors",
        revision="8625d6aff06a55aa842d9c2e48269c700f9c72d6",
    )
    base = snapshot_download(
        BASE,
        revision="37ec512624d61f7aa208f7ea8140a131f93afc9a",
        allow_patterns=list(BASE_FILES),
    )
    with TemporaryDirectory(prefix="game-editing-") as temporary:
        work = Path(temporary)
        models = work / "models"
        wan = models / BASE
        wan.parent.mkdir(parents=True)
        wan.symlink_to(base, target_is_directory=True)
        generated = work / "generated"
        subprocess.run(
            [
                sys.executable,
                SOURCE
                / "examples/wanvideo/model_inference/inference_gbuffer_caption.py",
                "--base",
                work,
                "--checkpoint",
                checkpoint,
                "--gpu",
                "0",
                "--prompt",
                args.prompt,
                "--style",
                "snowy_winter",
                "--gbuffer_dir",
                args.condition.resolve(),
                "--save_dir",
                generated,
                "--num_frames",
                "81",
                "--height",
                "480",
                "--width",
                "832",
                "--seed",
                str(args.seed),
                "--cfg_scale",
                "5.0",
                "--num_inference_steps",
                "50",
            ],
            env={**os.environ, "DIFFSYNTH_MODEL_BASE_PATH": str(models)},
            check=True,
        )
        (video,) = generated.glob("*/*.mp4")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(video, args.output)


if __name__ == "__main__":
    main()
