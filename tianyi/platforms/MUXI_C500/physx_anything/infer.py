"""Reconstruct a PhysX-Anything mesh on MetaX C500."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.physx import foreground_image
from tianyi.models.physx_anything.infer import CONFIG, decode_mesh, predict_voxels


def generate(image_path, output):
    config = json.loads(CONFIG.read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    # This public revision has the same decoder files as the archived snapshot.
    trellis = snapshot_download(
        repo_id=config["trellis"]["repo_id"],
        revision="25e0d31ffbebe4b5a97464dd851910efc3002d96",
        allow_patterns=config["trellis"]["allow_patterns"],
        ignore_patterns=["ckpts/slat_enc_*", "ckpts/ss_flow_*"],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image = foreground_image(image_path)
    coords = predict_voxels(image, checkpoint, config["processor"], output.parent)
    torch.cuda.empty_cache()
    decode_mesh(image, coords, checkpoint, Path(trellis)).export(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.image, args.output)


if __name__ == "__main__":
    main()
