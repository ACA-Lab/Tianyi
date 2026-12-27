"""Generate three object parts from one view and save their combined mesh."""

import argparse
import json
from pathlib import Path

import torch
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image
from src.pipelines.pipeline_partcrafter import PartCrafterPipeline


@torch.inference_mode()
def reconstruct(images, output, *, device="cuda"):
    torch.set_num_threads(4)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    model = PartCrafterPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.float16
    ).to(device, torch.float16)
    with Image.open(images["front"]) as image:
        meshes = model(
            image=[image] * 3,
            attention_kwargs={"num_parts": 3},
            num_tokens=1024,
            generator=torch.Generator(device=device).manual_seed(2239),
            num_inference_steps=50,
            guidance_scale=7.0,
            max_num_expanded_coords=1_000_000_000,
            use_flash_decoder=False,
        ).meshes
    parts = output.parent / f"{output.stem}_parts"
    parts.mkdir(parents=True, exist_ok=True)
    geometry = []
    for index, mesh in enumerate(meshes):
        path = parts / f"part_{index}.obj"
        mesh.export(path)
        geometry.append(trimesh.load(path, force="mesh", process=False))
    trimesh.util.concatenate(geometry).export(output)


def main(generate=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate({"front": args.image}, args.output)


if __name__ == "__main__":
    main()
