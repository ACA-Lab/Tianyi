"""Reconstruct and export PhysX-Omni part meshes from one image."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download
from physx_omni_voxels import (
    decode_voxel_2drle_by_z,
    string_to_runs_by_z_lossless_robust,
)
from trellis.pipelines import TrellisImageTo3DPipeline

from tianyi.models.physx import (
    foreground_image,
    image_query,
    load_vlm,
    mesh_arrays,
    part_query,
    respond,
    seed_generation,
)

CONFIG = Path(__file__).with_name("config.json")
PROMPT = Path("/opt/tianyi/physx-omni/dataset/example_64_finetune_rle.txt")


def predict_parts(image, checkpoint, processor, output, loader=load_vlm):
    seed_generation(42)
    vlm = loader(checkpoint, processor)
    messages = image_query(image, PROMPT.read_text())
    overview = respond(vlm, messages, max_length=32768)
    (output / "object_description.txt").write_text(overview)
    parts = []
    while f"l_{len(parts)}" in overview:
        index = len(parts)
        question = (
            f"Based on the structured description of l_{index}, generate its 3D voxel "
            "(grid=64) in the 3D RLE (linear scan) format. Output one run per line as: "
            "start_index length"
        )
        description = respond(
            vlm, part_query(messages, overview, question), max_length=32768
        )
        (output / f"part_{index:02d}.txt").write_text(description)
        layers = string_to_runs_by_z_lossless_robust(description, D=64)
        parts.append(decode_voxel_2drle_by_z(layers, shape=(64, 64, 64)))
    return parts


@torch.inference_mode()
def decode_parts(image, parts, trellis, output, device="cuda"):
    seed_generation(42)
    pipe = TrellisImageTo3DPipeline.from_pretrained(trellis)
    pipe.to(torch.device(device))
    offsets = np.cumsum([0, *(len(part) for part in parts)])
    boundaries = list(zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True))
    coords = np.concatenate(parts)
    coords = np.pad(coords, ((0, 0), (1, 0)))
    result = pipe.run_decoder(
        torch.as_tensor(coords, device=device, dtype=torch.int32),
        image,
        seed=42,
        eachcoords=boundaries,
        formats=["mesh"],
        slat_sampler_params={"steps": 8},
    )
    meshes = []
    for index, part in enumerate(result):
        if part is None:
            continue
        vertices, faces = mesh_arrays(part)
        if len(vertices) and len(faces):
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            mesh.export(output / f"part_{index:02d}.ply")
            meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def generate(image_path, output, *, device="cuda", loader=load_vlm):
    config = json.loads(CONFIG.read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    trellis = snapshot_download(**config["trellis"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image = foreground_image(image_path)
    parts = predict_parts(image, checkpoint, config["processor"], output.parent, loader)
    torch.get_device_module(device).empty_cache()
    decode_parts(image, parts, trellis, output.parent, device).export(output)
    return output


def main(generate_mesh=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate_mesh(args.image, args.output)


if __name__ == "__main__":
    main()
