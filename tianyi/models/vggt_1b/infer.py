"""Predict camera extrinsics and intrinsics from ordered views with VGGT-1B."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = VGGT()
    model.load_state_dict(load_file(hf_hub_download(**config["checkpoint"])))
    return model.to(device).eval()


@torch.inference_mode()
def cameras(model, paths):
    device = next(model.parameters()).device
    images = load_and_preprocess_images([str(p) for p in paths]).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        predictions = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    return extrinsic.float().cpu().numpy(), intrinsic.float().cpu().numpy()


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    extrinsic, intrinsic = cameras(load_model(device=device), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, extrinsic=extrinsic, intrinsic=intrinsic)


if __name__ == "__main__":
    main()
