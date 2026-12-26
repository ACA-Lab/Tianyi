"""Reconstruct a mesh from a foreground RGBA image with TRELLIS on MetaX C500."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline

from tianyi.models.trellis_image_large.infer import CONFIG
from tianyi.models.trellis_text import generate


class PatchProjection(torch.nn.Module):
    """Run the DINOv2 patch convolution in FP32 on the CPU."""

    def __init__(self, projection):
        super().__init__()
        self.projection = projection.cpu()

    def forward(self, image):
        return self.projection(image.cpu().contiguous()).to(image.device)


def reconstruct(images, output, seed=42, steps=8):
    with Image.open(images["front"]) as source:
        image = source.convert("RGBA")
    if image.getchannel("A").getextrema() == (255, 255):
        raise ValueError("The input image needs a foreground alpha mask")

    checkpoint = json.loads(CONFIG.read_text())["checkpoint"]
    torch.set_num_threads(4)
    model = snapshot_download(**checkpoint, allow_patterns=["pipeline.json", "ckpts/*"])
    pipe = TrellisImageTo3DPipeline.from_pretrained(model)
    pipe.cuda()
    embedding = pipe.models["image_cond_model"].patch_embed
    embedding.proj = PatchProjection(embedding.proj)
    generate(pipe, image, seed, output, steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    reconstruct({"front": args.image}, args.output, args.seed, args.steps)


if __name__ == "__main__":
    main()
