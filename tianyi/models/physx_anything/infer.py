"""Reconstruct PhysX-Anything geometry from the model's voxel conversation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download
from trellis.pipelines import TrellisImageTo3DPipeline

from tianyi.models.physx import (
    foreground_image,
    image_query,
    load_vlm,
    mesh_arrays,
    part_query,
    respond,
    seed_decoder,
)

CONFIG = Path(__file__).with_name("config.json")
PROMPT = Path("/opt/tianyi/physx-anything/dataset/overall_prompt.txt")


def voxel_coords(text):
    indices = set()
    for token in text.split():
        if "-" in token:
            start, end = sorted(map(int, token.split("-")))
            indices.update(range(max(0, start), min(32767, end) + 1))
        else:
            indices.add(max(0, min(32767, int(token))))
    encoded = np.asarray(sorted(indices), dtype=np.int64)
    return np.column_stack((encoded >> 10, (encoded >> 5) & 31, encoded & 31))


def predict_voxels(image, checkpoint, processor, output):
    seed_decoder(42)
    vlm = load_vlm(checkpoint / "vlm", processor, min_pixels=65536, max_pixels=262144)
    image_processor = vlm[1].image_processor
    image_processor.min_pixels = image_processor.size["shortest_edge"] = 65536
    image_processor.max_pixels = image_processor.size["longest_edge"] = 262144
    messages = image_query(image, PROMPT.read_text())
    overview = respond(vlm, messages, max_new_tokens=2048)
    (output / "object_description.txt").write_text(overview)
    parts = []
    while f"l_{len(parts)}" in overview:
        index = len(parts)
        question = (
            f"Based on the structured description of l_{index}, generate its 3D voxel grid "
            "in the following format (voxel grid=32, use numbers from 0 to 32767, "
            "merge maximal consecutive runs: 199...216 -> 199-216): 184 198 199-216 230-237..."
        )
        text = respond(
            vlm, part_query(messages, overview, question), max_new_tokens=2048
        )
        (output / f"part_{index:02d}.txt").write_text(text)
        parts.append(voxel_coords(text))
    return np.concatenate(parts)


@torch.inference_mode()
def decode_mesh(image, coords, checkpoint, trellis):
    seed_decoder(42)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        # Resolve the decoder's sibling references from a real directory.
        (root / "decoder").mkdir()
        for name in ("pipeline.json", "ckpt_new"):
            (root / "decoder" / name).symlink_to(checkpoint / "decoder" / name)
        (root / "trellis").symlink_to(trellis, target_is_directory=True)
        decoder = TrellisImageTo3DPipeline.from_pretrained(str(root / "decoder"))
    decoder.cuda()
    coords = coords + 16
    structure = torch.zeros((1, 64, 64, 64), dtype=torch.long)
    structure[:, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
    result = decoder.run_control(
        structure.cuda().float().unsqueeze(0),
        image,
        seed=42,
        formats=["mesh"],
        sparse_structure_sampler_params={"steps": 8},
        slat_sampler_params={"steps": 8},
    )
    vertices, faces = mesh_arrays(result)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def generate(image_path, output):
    config = json.loads(CONFIG.read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    trellis = Path(snapshot_download(**config["trellis"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    image = foreground_image(image_path)
    coords = predict_voxels(image, checkpoint, config["processor"], output.parent)
    torch.cuda.empty_cache()
    decode_mesh(image, coords, checkpoint, trellis).export(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.image, args.output)


if __name__ == "__main__":
    main()
