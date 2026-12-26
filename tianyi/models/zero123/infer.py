"""Generate a novel view from a source image with Zero-1-to-3."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config
from omegaconf import OmegaConf
from PIL import Image

from tianyi.models.zero123_clip import download_clip

CONFIG = Path(__file__).with_name("config.json")
NETWORK = Path("/opt/tianyi/zero123/configs/sd-objaverse-finetune-c_concat-256.yaml")
DEVICE = torch.device("cuda:0")
DEFAULT_SEED = 428
NOMINAL_DISTANCE = 0.0


def load_model(seed, *, device=DEVICE):
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    model_config = OmegaConf.load(NETWORK).model
    model_config.params.cond_stage_config.params = {"model": download_clip()}
    torch.manual_seed(seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = instantiate_from_config(model_config)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval().to(device)
    return model, DDIMSampler(model), config["sampling"]


def prepare_source(path, *, device=DEVICE):
    with Image.open(path) as image:
        rgba = image.convert("RGBA").resize((256, 256), Image.Resampling.LANCZOS)
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white, rgba).convert("RGB")
    pixels = np.asarray(rgb, dtype=np.float32) / 255
    return torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device) * 2 - 1


@torch.no_grad()
def generate_views(model_bundle, source, angles):
    model, sampler, sampling = model_bundle
    pixels = prepare_source(source, device=model.device)
    with model.ema_scope():
        encoded = model.get_learned_conditioning(pixels)
        for elevation, azimuth, distance in angles:
            azimuth = math.radians(azimuth)
            camera = encoded.new_tensor(
                [
                    math.radians(elevation),
                    math.sin(azimuth),
                    math.cos(azimuth),
                    distance,
                ]
            )
            cross = model.cc_projection(
                torch.cat([encoded, camera[None, None]], dim=-1)
            )
            image_latent = model.encode_first_stage(pixels).mode().detach()
            cond = {"c_crossattn": [cross], "c_concat": [image_latent]}
            uncond = {
                "c_crossattn": [torch.zeros_like(cross)],
                "c_concat": [torch.zeros_like(image_latent)],
            }
            latent, _ = sampler.sample(
                S=sampling["steps"],
                conditioning=cond,
                batch_size=1,
                shape=[4, 32, 32],
                verbose=False,
                unconditional_guidance_scale=sampling["guidance"],
                unconditional_conditioning=uncond,
                eta=sampling["eta"],
                x_T=None,
            )
            rgb = ((model.decode_first_stage(latent).clamp(-1, 1) + 1) * 127.5).byte()
            yield Image.fromarray(rgb[0].permute(1, 2, 0).cpu().numpy())


def main(*, loader=load_model):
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
