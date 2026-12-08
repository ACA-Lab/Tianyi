"""Reconstruct a shape from three labeled views with Hunyuan3D-2mv."""

import argparse
from pathlib import Path

import torch
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hunyuan_shape import ShapeGenerator


def reconstruct(images, output):
    torch.set_num_threads(2)
    model = ShapeGenerator(
        Hunyuan3DDiTFlowMatchingPipeline, Path(__file__).with_name("config.json")
    )
    views = {label: str(path) for label, path in images.items()}
    model.save_mesh(
        views,
        output,
        generator=torch.manual_seed(42),
        num_inference_steps=30,
        octree_resolution=380,
        num_chunks=20000,
        output_type="trimesh",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--back", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruct(
        {"front": args.front, "left": args.left, "back": args.back}, args.output
    )


if __name__ == "__main__":
    main()
