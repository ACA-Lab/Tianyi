"""Estimate camera poses with the AnySplat pose encoder."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from src.model.encoder.vggt.utils.load_fn import load_and_preprocess_images
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.model.anysplat import AnySplat


def load_model(device="cuda"):
    snapshot = snapshot_download(
        "lhjiang/anysplat",
        revision="d2e8c343672646041ad4ea518184968f94362f01",
        allow_patterns=["config.json", "model.safetensors"],
    )
    return (
        AnySplat.from_pretrained(snapshot, local_files_only=True, strict=True)
        .to(device)
        .eval()
    )


@torch.no_grad()
def infer(model, paths, seed, device="cuda"):
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    images = load_and_preprocess_images([str(path) for path in paths])[None].to(device)
    encoder = model.encoder
    with torch.autocast(device.type, dtype=torch.bfloat16):
        tokens, _ = encoder.aggregator(
            images, intermediate_layer_idx=encoder.cfg.intermediate_layer_idx
        )
    with torch.autocast(device.type, enabled=False):
        pose = encoder.camera_head([token.float() for token in tokens])[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, images.shape[-2:])
    return extrinsic.float().cpu().numpy(), intrinsic.float().cpu().numpy()


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", type=Path, nargs="+")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL records with images, seed and output"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.images:
        if args.output is None:
            parser.error("--images requires --output")
        requests = [vars(args)]
    else:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    torch.set_num_threads(4)
    model = load_model(device)
    for request in requests:
        extrinsic, intrinsic = infer(model, request["images"], request["seed"], device)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, extrinsic_w2c=extrinsic, intrinsic=intrinsic)


if __name__ == "__main__":
    main()
