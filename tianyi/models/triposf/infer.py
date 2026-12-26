"""Reconstruct a normalized mesh with the TripoSF 256-to-1024 VAE."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import inference as triposf
import numpy as np
import torch
import trimesh
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf


def load_model(model_type=triposf.TripoSFVAEInference, *, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = Path(triposf.__file__).parent
    author_config = OmegaConf.load(source / "configs" / "TripoSFVAE_1024.yaml")
    model_config = OmegaConf.merge(
        OmegaConf.structured(triposf.TripoSFVAEInference.Config), author_config
    )
    model_config.weight = hf_hub_download(**config["checkpoint"])
    torch.set_num_threads(4)
    return model_type(model_config).to(device).eval()


def prepare_mesh(model, mesh, normalized, seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    normalized.parent.mkdir(parents=True, exist_ok=True)
    triposf.normalize_mesh(mesh).export(normalized)
    voxels, points = triposf.load_quantized_mesh_original(
        str(normalized),
        volume_resolution=model.cfg.resolution,
        use_normals=model.cfg.use_normals,
        pc_sample_number=model.cfg.sample_points_num,
        seed=seed,
    )
    return voxels, points


@torch.inference_mode()
def reconstruct(model, mesh, output, normalized, seed):
    voxels, points = prepare_mesh(model, mesh, normalized, seed)
    device = next(model.parameters()).device
    coords = (
        torch.cat([torch.zeros_like(voxels[:, :1]), voxels], dim=-1).int().to(device)
    )
    with torch.autocast(device.type, dtype=torch.float16):
        result = model(points.to(device)[None], coords)[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    vertices = result.vertices.detach().float().cpu().numpy()
    faces = result.faces.detach().cpu().numpy()
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(output)


def main(model_loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        normalized = Path(directory) / "input.obj"
        reconstruct(model_loader(), args.mesh, args.output, normalized, args.seed)


if __name__ == "__main__":
    main()
