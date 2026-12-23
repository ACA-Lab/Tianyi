"""Decompose a mesh into named parts with CubePart on one MLU590."""

import argparse
import colorsys
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import trimesh
import yaml
from cube_part.pipelines import PartShapeDenoiserPipeline, ShapeInput
from cube_part.utils.mesh import load_mesh, sample_surface
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

SOURCE = Path("/opt/tianyi/cubepart")
REPO = "Roblox/cubepart"
REVISION = "28431d124e77040fcaf34c0a71623ff61d35a6c0"


class CubePartPipeline(PartShapeDenoiserPipeline):
    def place_models(self):
        self.device = torch.device("mlu:0")
        self.system.shape_model.to(self.device)
        for tensor in (self.system.shape_model_shift, self.system.shape_model_scale):
            tensor.data = tensor.data.to(self.device)

    def prepare_latents(self, batch_size, num_latents, seed=None):
        latents = super().prepare_latents(batch_size, num_latents, seed)
        if seed is None:
            return latents
        noise, _ = normal_noise(seed, latents.numel())
        return torch.from_numpy(noise).view_as(latents).to(latents)

    def input_to_part_shape(self, *args, **kwargs):
        self.system.shape_model.cpu()
        torch.mlu.empty_cache()
        self.system.base_model.to(self.device)
        self.system.diffusion_model.to(self.device)
        return super().input_to_part_shape(*args, **kwargs)

    def decode_shape(self, *args, **kwargs):
        self.system.base_model.cpu()
        self.system.diffusion_model.cpu()
        torch.clear_autocast_cache()
        torch.mlu.empty_cache()
        self.system.shape_model.to(self.device)
        return super().decode_shape(*args, **kwargs)


def load_pipeline():
    encoder = json.loads(Path(__file__).with_name("encoder.json").read_text())
    image_config = Path(
        hf_hub_download(
            "Qwen/Qwen-Image",
            "transformer/config.json",
            revision="75e0b4be04f60ec59a75f475837eced720f823b6",
        )
    )
    if (
        hashlib.sha256(image_config.read_bytes()).hexdigest()
        != "1bd1ef23f159b4eb3c894eaecc2ac2b9ab5ad31ca1bf8ecc0b0f71081f0730b5"
    ):
        raise ValueError("Unexpected Qwen-Image transformer config")
    config = yaml.safe_load(
        (SOURCE / "configs/shape_denoiser_multimesh.yaml").read_text()
    )
    config["system"]["base_model_path"] = str(download_files(**encoder))
    config["system"]["diffusion_model_type"] = str(image_config.parents[1])
    weights = hf_hub_download(REPO, "multi_part_dit.safetensors", revision=REVISION)
    vae = hf_hub_download(REPO, "vae.safetensors", revision=REVISION)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "shape_denoiser.yaml"
        path.write_text(yaml.safe_dump(config))
        pipeline = CubePartPipeline(
            config_path=str(path),
            checkpoint_path=weights,
            vae_checkpoint_path=vae,
            device="cpu",
            extract_geometry_fn_name="extract_geometry_coarse_to_fine",
        )
    pipeline.place_models()
    return pipeline


@torch.no_grad()
def generate(pipeline, args):
    mesh, _, _ = load_mesh(str(args.mesh))
    surface = sample_surface(mesh, num_samples=128_000)
    points = torch.from_numpy(surface).to(pipeline.device).unsqueeze(0).float()
    latents, _ = pipeline.encode_shape(points)
    meshes = pipeline.input_to_part_shape(
        ShapeInput(prompt=[args.parts], latents=latents),
        guidance_scale=7.5,
        resolution_base=8.5,
        scheduler_type="dpm_solver",
        timeshift=4.0,
        num_inference_steps=args.steps,
        seed=args.seed,
        output_mesh=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for index, (name, (vertices, faces)) in enumerate(
        zip(args.parts, meshes, strict=True)
    ):
        if vertices is None:
            raise ValueError(f"CubePart returned no geometry for {name}")
        filename = f"part_{index:02d}_{name.replace(' ', '_')}"
        part = trimesh.Trimesh(vertices, faces)
        part.export(args.output_dir / f"{filename}.glb")
        color = colorsys.hsv_to_rgb(index / len(args.parts), 0.55, 0.95)
        part.visual.face_colors = [int(channel * 255) for channel in color]
        scene.add_geometry(part, geom_name=filename)
    scene.export(args.output_dir / "parts.glb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/cubepart"))
    args = parser.parse_args()
    if len(args.parts) > 8:
        parser.error("CubePart supports at most eight part names")
    if any("/" in part or "\\" in part for part in args.parts):
        parser.error(
            "Part names become GLB filenames and must not contain path separators"
        )
    set_precision()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    generate(load_pipeline(), args)


if __name__ == "__main__":
    main()
