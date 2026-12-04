"""Generate a textured GLB from a foreground image with Pixal3D."""

import argparse
import json
from pathlib import Path

import pooch
import torch
from huggingface_hub import snapshot_download
from pixal3d_inference import run_inference

from tianyi.models.modelscope_files import download_files

CONFIG = Path(__file__).with_name("config.json")


def generate(image, output, seed=42):
    config = json.loads(CONFIG.read_text())
    model_path = snapshot_download(**config["checkpoint"])
    dino_path = download_files(**config["dino"])
    naf_path = pooch.retrieve(
        **config["naf"], path=Path(torch.hub.get_dir()) / "checkpoints"
    )
    run_inference(
        image_path=str(image),
        output_path=str(output),
        model_path=model_path,
        seed=seed,
        dino_path=str(dino_path),
        naf_checkpoint=naf_path,
        remove_background=False,
        **config["sampling"],
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate(args.image, args.output, args.seed)


if __name__ == "__main__":
    main()
