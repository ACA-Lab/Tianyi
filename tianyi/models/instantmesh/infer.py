"""Generate six views and reconstruct a vertex-colored InstantMesh OBJ."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import (
    DiffusionPipeline,
    EulerAncestralDiscreteScheduler,
    UNet2DConditionModel,
)
from einops import rearrange
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from PIL import Image
from src.utils import train_util
from src.utils.camera_util import get_zero123plus_input_cameras
from src.utils.mesh_util import save_obj
from torchvision.transforms import InterpolationMode, v2

UPSTREAM = Path(train_util.__file__).resolve().parents[2]


def load_sources():
    torch.set_num_threads(4)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return {
        name: Path(snapshot_download(**selection)) for name, selection in config.items()
    }


def load_diffusion(sources):
    base = sources["zero123plus"]
    unet = UNet2DConditionModel.from_config(str(base / "unet")).to(dtype=torch.float16)
    pipe = DiffusionPipeline.from_pretrained(
        str(base),
        custom_pipeline=str(UPSTREAM / "zero123plus"),
        unet=unet,
        torch_dtype=torch.float16,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    state = torch.load(
        sources["checkpoint"] / "diffusion_pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
    )
    pipe.unet.load_state_dict(state, strict=True)
    return pipe.to("cuda")


@torch.inference_mode()
def generate_views(pipe, image, seed, steps):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    views = pipe(
        image,
        num_inference_steps=steps,
        guidance_scale=4.0,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).images[0]
    if views.size != (640, 960):
        raise ValueError(f"Unexpected six-view grid size: {views.size}")
    return views


def load_reconstructor(sources):
    config = OmegaConf.load(UPSTREAM / "configs/instant-mesh-large.yaml")
    config.model_config.params.encoder_model_name = str(sources["image_encoder"])
    model = train_util.instantiate_from_config(config.model_config)
    state = torch.load(
        sources["checkpoint"] / "instant_mesh_large.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    weights = {
        key.removeprefix("lrm_generator."): value
        for key, value in state.items()
        if key.startswith("lrm_generator.")
    }
    model.load_state_dict(weights, strict=True)
    model = model.to("cuda").eval()
    model.init_flexicubes_geometry("cuda", fovy=30.0)
    cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to("cuda")
    return model, cameras, config.infer_config


@torch.inference_mode()
def export_mesh(reconstructor, views, output):
    model, cameras, options = reconstructor
    pixels = np.asarray(views.convert("RGB"), dtype=np.float32) / 255
    images = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
    images = rearrange(images, "c (n h) (m w) -> (n m) c h w", n=3, m=2)
    images = v2.functional.resize(
        images.unsqueeze(0).to("cuda"),
        320,
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).clamp(0, 1)
    planes = model.forward_planes(images, cameras)
    vertices, faces, colors = model.extract_mesh(
        planes, use_texture_map=False, **options
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_obj(vertices, faces, colors, str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    sources = load_sources()
    diffusion = load_diffusion(sources)
    with Image.open(args.image) as image:
        views = generate_views(diffusion, image, args.seed, args.steps)
    del diffusion
    torch.cuda.empty_cache()
    export_mesh(load_reconstructor(sources), views, args.output)


if __name__ == "__main__":
    main()
