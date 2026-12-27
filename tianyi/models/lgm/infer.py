"""Reconstruct a Gaussian splat PLY from four images and camera poses."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from core.models import LGM
from core.options import config_defaults
from core.utils import get_rays
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

CONFIG = Path(__file__).with_name("config.json")
DEVICE = torch.device("cuda:0")


def load_model(device=DEVICE):
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    torch.set_num_threads(4)
    options = replace(config_defaults["big"], lambda_lpips=0)
    model = LGM(options)
    model.load_state_dict(load_file(checkpoint, device="cpu"), strict=True)
    return model.half().to(device).eval(), options


def camera_pose(path, radius, device=DEVICE):
    pose = torch.tensor(
        np.loadtxt(path).reshape(4, 4), device=device, dtype=torch.float32
    )
    pose[1] *= -1
    pose[[1, 2]] = pose[[2, 1]].clone()
    pose[:3, 1:3] *= -1
    pose[:3, 3] *= radius / 1.5
    return pose


def generate(model_bundle, images, poses, output, device=DEVICE):
    model, options = model_bundle
    rgb = []
    for path in images:
        with Image.open(path) as image:
            resized = image.convert("RGB").resize(
                (options.input_size, options.input_size), Image.Resampling.LANCZOS
            )
        rgb.append(TF.to_tensor(resized).to(device))
    cameras = [camera_pose(path, options.cam_radius, device) for path in poses]
    transform = torch.eye(4, device=device)
    transform[2, 3] = options.cam_radius
    transform = transform @ torch.inverse(cameras[0])
    rays = []
    for pose in cameras:
        origin, direction = get_rays(
            transform @ pose, options.input_size, options.input_size, options.fovy
        )
        rays.append(
            torch.cat([torch.cross(origin, direction, dim=-1), direction], dim=-1)
        )
    rgb = TF.normalize(torch.stack(rgb), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    inputs = torch.cat([rgb, torch.stack(rays).permute(0, 3, 1, 2)], dim=1)[None]
    compute = next(model.parameters()).device
    with torch.inference_mode(), torch.autocast(compute.type, dtype=torch.float16):
        gaussians = model.forward_gaussians(inputs.to(compute)).to(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.gs.save_ply(gaussians, str(output))
    return gaussians, transform


def main(device=DEVICE, *, geometry_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs=4, required=True)
    parser.add_argument("--poses", type=Path, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(
        load_model(device),
        args.images,
        args.poses,
        args.output,
        geometry_device or device,
    )


if __name__ == "__main__":
    main()
