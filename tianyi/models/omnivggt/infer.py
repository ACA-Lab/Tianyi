"""Predict multi-view depth from RGB images without camera or depth priors."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from omnivggt.models.omnivggt import OmniVGGT
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms.functional import to_tensor


def load_model(*, device="cuda"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    model = OmniVGGT()
    model.load_state_dict(load_file(hf_hub_download(**checkpoint)), strict=True)
    return model.to(device).eval()


def rgb_inputs(paths):
    frames = []
    for path in paths:
        with Image.open(path) as image:
            if image.mode == "RGBA":
                background = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(background, image)
            height = round(image.height * (518 / image.width) / 14) * 14
            resized = image.convert("RGB").resize(
                (518, height), Image.Resampling.BICUBIC
            )
            if height > 518:
                top = (height - 518) // 2
                resized = resized.crop((0, top, 518, top + 518))
            frames.append(to_tensor(resized))
    images = torch.stack(frames)
    n, _, height, width = images.shape
    return {
        "images": images,
        "extrinsics": torch.zeros(1, n, 3, 4),
        "intrinsics": torch.zeros(1, n, 3, 3),
        "depth": torch.zeros(1, n, height, width, 1),
        "mask": torch.zeros(1, n, height, width),
    }


@torch.inference_mode()
def infer_scene(model, paths):
    device = next(model.parameters()).device
    inputs = {name: tensor.to(device) for name, tensor in rgb_inputs(paths).items()}
    pred = model.inference(**inputs, depth_gt_index=[], camera_gt_index=[])
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    return {f"depth_{i}": view for i, view in enumerate(depth)}


def depth_maps(arrays):
    return list(arrays.values())


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    output = infer_scene(load_model(device=device), args.images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)


if __name__ == "__main__":
    main()
