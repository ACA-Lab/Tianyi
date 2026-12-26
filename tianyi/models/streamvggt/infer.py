"""Stream a sequence of RGB images through StreamVGGT and save their depth maps."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from streamvggt.models.streamvggt import StreamVGGT
from streamvggt.utils.load_fn import load_and_preprocess_images


def load_model(device="cuda"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    weights = hf_hub_download(**checkpoint)
    model = StreamVGGT()
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval().to(device)


@torch.no_grad()
def predict_depth(model, paths):
    device = next(model.parameters()).device
    images = load_and_preprocess_images([str(path) for path in paths]).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        result = model.inference([{"img": image[None]} for image in images])
        depth = torch.stack([view["depth"] for view in result.ress], dim=1)
    return depth.float().cpu().numpy()


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    depth = predict_depth(load_model(device), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, depth=depth)


if __name__ == "__main__":
    main()
