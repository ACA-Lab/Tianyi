"""Estimate camera poses from an image pair with FreeSplatter-S."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from freesplatter.utils.infer_util import instantiate_from_config
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms import InterpolationMode, v2

SOURCE = Path("/opt/tianyi/freesplatter")


def load_model(*, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    torch.set_num_threads(4)
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    native = OmegaConf.load(SOURCE / "configs/freesplatter-scene.yaml")
    model = instantiate_from_config(native.model)
    model.load_state_dict(load_file(checkpoint), strict=True)
    return model.eval().to(device), config


def image_tensor(path, size):
    with Image.open(path) as file:
        image = np.array(file.convert("RGB"))
    image = torch.from_numpy(image).float().div(255).permute(2, 0, 1)
    square = v2.functional.center_crop(image, min(image.shape[-2:]))
    return v2.functional.resize(
        square, size, interpolation=InterpolationMode.BICUBIC, antialias=True
    ).clamp(0, 1)


@torch.inference_mode()
def predict_poses(model, config, images, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)
    views = torch.stack([image_tensor(path, config["image_size"]) for path in images])
    views = views.to(model.pp.device)
    gaussians = model.forward_gaussians(views.unsqueeze(0))
    if not torch.isfinite(gaussians).all():
        raise ValueError("FreeSplatter produced non-finite Gaussians")
    poses, focals = model.estimate_poses(
        views, gaussians, use_first_focal=True, pnp_iter=config["pnp_iterations"]
    )
    if (
        not torch.isfinite(poses).all()
        or not torch.isfinite(focals).all()
        or (focals <= 0).any()
    ):
        raise ValueError("FreeSplatter produced an invalid camera or focal length")
    return poses.cpu().numpy(), focals.cpu().numpy()


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model, config = load_model(device=device)
    poses, focals = predict_poses(model, config, args.images, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, c2w=poses, focals=focals, seed=args.seed)


if __name__ == "__main__":
    main()
