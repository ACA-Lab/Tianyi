"""Estimate a surface model from one satellite image with Sat3DGen."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms
from transformers import modeling_utils

from tianyi.platforms.MLU_590.precision import set_precision

MODEL = {
    "repo_id": "qian43/Sat3DGen",
    "revision": "fa0ed75aff7f42dcd749764787c0184fcab0b12c",
}
DEVICE = "mlu:0"


def load_model():
    # The archived checkpoint supplies every DINOv3 tensor.
    for package in ("peft", "xformers"):
        sys.modules[package] = None
    modeling_utils.no_init_weights = modeling_utils.init.no_init_weights
    from source.generator import Sat3DGen

    config = hf_hub_download(**MODEL, filename="config.json")
    checkpoint = hf_hub_download(
        **MODEL, filename="diffusion_pytorch_model.safetensors"
    )
    Sat3DGen._skip_backbone_weights = True
    try:
        model = Sat3DGen.from_config(Sat3DGen.load_config(config))
    finally:
        Sat3DGen._skip_backbone_weights = False
    weights = {
        key.replace(
            "unet_model.dino_model.layer.", "unet_model.dino_model.model.layer.", 1
        ): value
        for key, value in load_file(checkpoint).items()
    }
    model.load_state_dict(weights, strict=True)
    return model.eval().to(DEVICE)


@torch.no_grad()
def estimate(model, image):
    size = model.unet_model.patch_size * 16
    prepare = transforms.Compose(
        [
            transforms.Resize(
                (size, size), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    planes = model.from_sat_to_triplane(prepare(image).unsqueeze(0).to(DEVICE))
    result = model.from_3D_to_results(
        planes, syn_pano=False, syn_sat=True, random_sat_crop=False
    )
    return ((2 - result.sat_output.image_depth) / 2).squeeze().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_precision()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.mlu.manual_seed_all(args.seed)
    model = load_model()
    with Image.open(args.image) as image:
        surface = estimate(model, image.convert("RGB"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        np.savez_compressed(file, surface)


if __name__ == "__main__":
    main()
