"""Reconstruct a mesh from a foreground RGBA image with TRELLIS on MLU590."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.platforms.MLU_590.precision import set_precision


def voxel_mean(features, coords, parents, count):
    """Pool unique 2x2x2 children in spatial order, including the zero row."""
    z, y, x = coords[:, 1:].unbind(1)
    child = (z % 2) * 4 + (y % 2) * 2 + (x % 2)
    slots = parents * 8 + child
    # Every child has exactly one writer. Atomic FP16 scatter_add can round
    # differently on successive evaluations of the same sparse structure.
    packed = features.new_zeros((count * 8, features.shape[1] + 1))
    packed[slots, :-1] = features
    packed[slots, -1] = 1
    sums = packed.view(count, 8, -1).sum(dim=1, dtype=torch.float32)
    return (sums[:, :-1] / (sums[:, -1:] + 1)).to(features.dtype)


def pool_features(module, inputs, output):
    source = inputs[0]
    parents = output.get_spatial_cache("upsample_(2, 2, 2)_idx")
    pooled = voxel_mean(source.feats, source.coords, parents, len(output.coords))
    return output.replace(pooled)


@contextmanager
def stable_pooling(pipe):
    # Keep TRELLIS's own coordinate layout and the inverse map used by upsampling.
    pool = pipe.models["slat_flow_model"].input_blocks[-1].updown
    if pool.factor != 2:
        raise ValueError("Expected 2x2x2 TRELLIS downsampling")
    with pool.register_forward_hook(pool_features):
        yield


def reconstruct(images, output, seed=42, steps=8, *, config, adapt=None):
    with Image.open(images["front"]) as source:
        image = source.convert("RGBA")
    if image.getchannel("A").getextrema() == (255, 255):
        raise ValueError("The input image needs a foreground alpha mask")

    torch.set_num_threads(4)
    set_precision()
    from trellis.pipelines import TrellisImageTo3DPipeline

    checkpoint = json.loads(config.read_text())["checkpoint"]
    model = snapshot_download(**checkpoint, allow_patterns=["pipeline.json", "ckpts/*"])
    pipe = TrellisImageTo3DPipeline.from_pretrained(model)
    pipe.to(torch.device("mlu"))
    sampler = {"steps": steps}
    with torch.inference_mode(), adapt(pipe) if adapt else nullcontext():
        mesh = pipe.run(
            image,
            seed=seed,
            num_samples=1,
            formats=["mesh"],
            sparse_structure_sampler_params=sampler,
            slat_sampler_params=sampler,
        )["mesh"][0]

    output.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(
        vertices=mesh.vertices.cpu().numpy(),
        faces=mesh.faces.cpu().numpy(),
        process=False,
    ).export(output)


def main(config, description, *, default_steps=8, adapt=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=default_steps)
    args = parser.parse_args()
    reconstruct(
        {"front": args.image},
        args.output,
        args.seed,
        args.steps,
        config=config,
        adapt=adapt,
    )
