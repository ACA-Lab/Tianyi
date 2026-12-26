"""Reconstruct an object with the five-step Hunyuan3D-2mini Turbo shape model."""

import argparse
from pathlib import Path

import torch
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from PIL import Image

from tianyi.models.hunyuan_shape import ShapeGenerator


def reconstruct(images, output):
    torch.set_num_threads(1)
    model = ShapeGenerator(
        Hunyuan3DDiTFlowMatchingPipeline, Path(__file__).with_name("config.json")
    )
    with Image.open(images["front"]) as source:
        model.save_mesh(
            source.convert("RGBA"),
            output,
            generator=torch.manual_seed(42),
            num_inference_steps=5,
            octree_resolution=380,
            num_chunks=20000,
            output_type="trimesh",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruct({"front": args.image}, args.output)


if __name__ == "__main__":
    main()
