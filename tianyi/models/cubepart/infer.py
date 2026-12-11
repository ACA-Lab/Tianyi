"""Decompose a mesh into named parts with CubePart on two A100s."""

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

SOURCE = Path("/opt/tianyi/cubepart")
REPO = "Roblox/cubepart"
REVISION = "28431d124e77040fcaf34c0a71623ff61d35a6c0"


class TwoDevicePipeline(PartShapeDenoiserPipeline):
    denoising_device = torch.device("cuda:1")

    def place_models(self):
        self.system.shape_model.to("cuda:0")
        self.system.base_model.to("cuda:1")
        self.system.diffusion_model.to("cuda:1")
        self.system.shape_model_shift.data = self.system.shape_model_shift.data.to(
            "cuda:1"
        )
        self.system.shape_model_scale.data = self.system.shape_model_scale.data.to(
            "cuda:1"
        )
        self.device = torch.device("cuda:0")

    def decode_shape(self, shape_ids, *args, **kwargs):
        denoising_device = self.device
        self.device = torch.device("cuda:0")
        try:
            return super().decode_shape(shape_ids.to(self.device), *args, **kwargs)
        finally:
            self.device = denoising_device


def load_pipeline(pipeline_cls=TwoDevicePipeline):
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
        pipeline = pipeline_cls(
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
    pipeline.device = pipeline.denoising_device
    torch.cuda.empty_cache()
    meshes = pipeline.input_to_part_shape(
        ShapeInput(prompt=[args.parts], latents=latents.to(pipeline.device)),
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


def main(pipeline_cls=TwoDevicePipeline):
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
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    generate(load_pipeline(pipeline_cls), args)


if __name__ == "__main__":
    main()
