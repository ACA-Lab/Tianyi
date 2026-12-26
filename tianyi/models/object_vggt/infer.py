"""Predict camera parameters and dense geometry from ordered RGBA object views."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def load_model(*, device="cuda"):
    checkpoint = hf_hub_download(
        "Stable-X/vggt-object-v0-1",
        filename="model.safetensors",
        revision="aac569c280b52ccda1c84a81cd0e27e947bc2cf5",
    )
    model = VGGT()
    model.load_state_dict(load_file(checkpoint), strict=True)
    return model.eval().to(device)


@torch.no_grad()
def predict(model, paths, *, device="cuda"):
    views = []
    for path in paths:
        with Image.open(path) as image:
            views.append((image.convert("RGBA"),))
    images, _ = load_and_preprocess_images(views)
    images = images.to(device)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        predictions = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"], images.shape[-2:]
    )
    tensors = {"extrinsic": extrinsic, "intrinsic": intrinsic}
    tensors.update(
        {key: predictions[key] for key in ("depth", "world_points", "pose_enc")}
    )
    return {key: value.float().cpu().numpy() for key, value in tensors.items()}


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", nargs="+", type=Path)
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = json.loads(args.requests.read_text())
    else:
        if args.output is None:
            parser.error("--images requires --output")
        requests = [{"images": args.images, "output": args.output}]

    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = load_model(device=device)
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **predict(model, request["images"], device=device))


if __name__ == "__main__":
    main()
