"""Swin2SR image reconstruction with the checkpoint's processor and native scale."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor


def load(config, *, device="cuda"):
    weights = snapshot_download(**json.loads(config.read_text())["checkpoint"])
    processor = Swin2SRImageProcessor.from_pretrained(weights)
    model = Swin2SRForImageSuperResolution.from_pretrained(weights).eval().to(device)
    return processor, model


@torch.inference_mode()
def upscale(processor, model, image):
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt").to(model.device)
    pixels = model(**inputs).reconstruction[0].clamp(0, 1).mul(255).round().byte()
    scale = model.config.upscale
    pixels = pixels[:, : rgb.height * scale, : rgb.width * scale]
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def main(load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    processor, model = load_model()
    with Image.open(args.image) as image:
        result = upscale(processor, model, image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
