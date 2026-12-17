"""Generate six views on C500 and reconstruct a vertex-colored OBJ on CPU."""

import argparse
import json
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers.models.autoencoders import vae
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image
from src.utils import train_util
from src.utils.camera_util import get_zero123plus_input_cameras
from src.utils.mesh_util import save_obj
from torchvision.transforms import InterpolationMode, v2

from tianyi.models.instantmesh.infer import (
    UPSTREAM,
    generate_views,
    load_diffusion,
    load_sources,
)
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def render_views(pipe, image, seed, steps):
    # Only the two VAE draws and the per-step conditioning noise use device RNG.
    offsets = count(0, 4)
    randn = vae.randn_tensor
    add_noise = pipe.scheduler.add_noise

    def device_noise(sample):
        values = normal(seed, sample.numel(), start_offset=next(offsets))
        return torch.from_numpy(values.astype(np.float16)).reshape_as(sample).to(sample)

    def posterior(*args, **kwargs):
        return device_noise(randn(*args, **kwargs))

    def condition(latents, noise, timestep):
        return add_noise(latents, device_noise(noise), timestep)

    with (
        patch.object(vae, "randn_tensor", posterior),
        patch.object(pipe.scheduler, "add_noise", condition),
    ):
        return generate_views(pipe, image, seed, steps)


def load_mesh(sources):
    config = OmegaConf.load(UPSTREAM / "configs/instant-mesh-large.yaml")
    config.model_config.params.encoder_model_name = str(sources["image_encoder"])
    model = train_util.instantiate_from_config(config.model_config)
    state = torch.load(
        sources["checkpoint"] / "instant_mesh_large.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    model.load_state_dict(
        {
            key.removeprefix("lrm_generator."): value
            for key, value in state.items()
            if key.startswith("lrm_generator.")
        }
    )
    model.eval()
    model.init_flexicubes_geometry("cpu", fovy=30.0)
    cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0)
    return model, cameras, config.infer_config


@torch.inference_mode()
def export_mesh(reconstructor, views, output):
    model, cameras, options = reconstructor
    pixels = np.asarray(views.convert("RGB"), dtype=np.float32) / 255
    images = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
    images = rearrange(images, "c (n h) (m w) -> (n m) c h w", n=3, m=2)
    images = v2.functional.resize(
        images.unsqueeze(0),
        320,
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).clamp(0, 1)
    planes = model.forward_planes(images, cameras)
    vertices, faces, colors = model.extract_mesh(
        planes, use_texture_map=False, **options
    )
    save_obj(vertices, faces, colors, str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("views", "mesh"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image")
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--output", default="/outputs/mesh.obj")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    jobs = json.loads(args.requests.read_text()) if args.requests else [vars(args)]
    sources = load_sources()
    if args.stage == "views":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        pipe = load_diffusion(sources)
        for job in jobs:
            path = Path(job["output"]).with_suffix(".views.png")
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(job["image"]) as image:
                render_views(pipe, image, job["seed"], args.steps).save(path)
    else:
        model = load_mesh(sources)
        for job in jobs:
            output = Path(job["output"])
            with Image.open(output.with_suffix(".views.png")) as views:
                export_mesh(model, views, output)


if __name__ == "__main__":
    main()
