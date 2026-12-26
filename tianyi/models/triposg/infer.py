"""Reconstruct an object mesh from a foreground RGBA render with TripoSG."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download


@torch.inference_mode()
def reconstruct(images, output, pipeline_type=None):
    from image_process import prepare_image
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**settings["checkpoint"])
    image = prepare_image(str(images["front"]), bg_color=np.ones(3))
    model = (
        (pipeline_type or TripoSGPipeline)
        .from_pretrained(checkpoint, torch_dtype=torch.float16)
        .to("cuda", torch.float16)
    )
    generate_mesh(model, image, output, "cuda")


def generate_mesh(model, image, output, device):
    result = model(
        image=image,
        generator=torch.Generator(device=device).manual_seed(42),
        num_inference_steps=50,
        guidance_scale=7,
        num_tokens=2048,
        use_flash_decoder=False,
        dense_octree_depth=7,
        hierarchical_octree_depth=8,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result.meshes[0].export(output)


def main(reconstruct_mesh=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruct_mesh({"front": args.image}, args.output)


if __name__ == "__main__":
    main()
