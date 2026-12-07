"""Generate a novel view with Stability AI's Stable Zero123 checkpoint."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from extern.ldm_zero123.models.diffusion.ddim import DDIMSampler
from extern.ldm_zero123.util import instantiate_from_config
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from PIL import Image

from tianyi.models.zero123_clip import download_clip

CONFIG = Path(__file__).with_name("config.json")
NETWORK = Path(
    "/opt/tianyi/stable-zero123/load/zero123/sd-objaverse-finetune-c_concat-256.yaml"
)
DEVICE = torch.device("cuda:0")
DEFAULT_SEED = 1933
NOMINAL_DISTANCE = math.pi / 2


def load_model(seed, device=DEVICE):
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    model_config = OmegaConf.load(NETWORK).model
    model_config.params.cond_stage_config.params = {"model": download_clip()}
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = instantiate_from_config(model_config)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval().to(device)
    torch.manual_seed(seed)
    return model, DDIMSampler(model), config["sampling"]


def prepare_source(path, device):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    rgba = (
        cv2.resize(rgba, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 255
    )
    rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    pixels = torch.from_numpy(rgb)[None].permute(0, 3, 1, 2).contiguous().to(device)
    return pixels * 2 - 1


@torch.inference_mode()
def generate_views(model_bundle, source, angles):
    model, sampler, sampling = model_bundle
    image = prepare_source(source, model.device)
    embed = model.get_learned_conditioning(image)
    latent = model.encode_first_stage(image).mode()
    for elevation, azimuth, distance in angles:
        azimuth = np.deg2rad(azimuth)
        camera = embed.new_tensor(
            [[[np.deg2rad(elevation), np.sin(azimuth), np.cos(azimuth), distance]]]
        )
        projected = model.cc_projection(torch.cat([embed, camera], dim=-1))
        cond = {"c_crossattn": [projected], "c_concat": [latent]}
        uncond = {
            "c_crossattn": [torch.zeros_like(projected)],
            "c_concat": [torch.zeros_like(latent)],
        }
        sample, _ = sampler.sample(
            S=sampling["steps"],
            batch_size=1,
            shape=(4, 32, 32),
            conditioning=cond,
            unconditional_conditioning=uncond,
            unconditional_guidance_scale=sampling["guidance"],
            eta=sampling["eta"],
            verbose=False,
        )
        decoded = (model.decode_first_stage(sample) * 0.5 + 0.5).clamp(0, 1)
        rgb = decoded[0].permute(1, 2, 0).cpu().numpy()
        yield Image.fromarray((rgb * 255).round().astype(np.uint8))


def main(loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--azimuth", type=float, default=90)
    parser.add_argument("--elevation", type=float, default=0)
    parser.add_argument("--distance", type=float, default=NOMINAL_DISTANCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    model = loader(args.seed)
    angles = [(args.elevation, args.azimuth, args.distance)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    next(generate_views(model, args.image, angles)).save(args.output)


if __name__ == "__main__":
    main()
