"""Generate image variations with the original Lambda PLMS sampler."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import clip
import torch
from huggingface_hub import hf_hub_download
from ldm.models.diffusion.plms import PLMSSampler
from ldm.util import instantiate_from_config
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms.functional import to_tensor

CONFIG = Path(__file__).with_name("config.json")
ARCHITECTURE = "/opt/tianyi/sd-image-conditioned/configs/stable-diffusion/sd-image-condition-finetune.yaml"
DEVICE = "cuda:0"


def read_checkpoint(config):
    path = hf_hub_download(**config["checkpoint"])
    return torch.load(path, map_location="cpu", weights_only=False)["state_dict"]


def build_clip(weights):
    prefix = "cond_stage_model.model."
    clip_weights = {
        key.removeprefix(prefix): value
        for key, value in weights.items()
        if key.startswith(prefix)
    }
    return clip.model.build_model(clip_weights).float().eval()


def load_model(config, *, device=DEVICE):
    weights = read_checkpoint(config)
    with patch.object(clip, "load", return_value=(build_clip(weights), None)):
        model = instantiate_from_config(OmegaConf.load(ARCHITECTURE).model)
    model.load_state_dict(weights, strict=False)
    return model.to(device).eval()


def image_tensor(path, *, device=DEVICE):
    with Image.open(path) as image:
        return to_tensor(image.convert("RGB")).unsqueeze(0).to(device) * 2 - 1


@torch.no_grad()
def generate(model, image, seed, steps, guidance, height, width, *, device=DEVICE):
    """Sample a variation using the conditioning and decoding in Lambda's Gradio example."""
    torch.manual_seed(seed)
    torch.get_device_module(device).manual_seed_all(seed)
    sampler = PLMSSampler(model)
    with model.ema_scope():
        conditioning = model.get_learned_conditioning(
            image_tensor(image, device=device)
        )
        unconditional = torch.zeros_like(conditioning) if guidance != 1 else None
        latent, _ = sampler.sample(
            S=steps,
            conditioning=conditioning,
            batch_size=1,
            shape=[model.channels, height // 8, width // 8],
            verbose=False,
            unconditional_guidance_scale=guidance,
            unconditional_conditioning=unconditional,
            eta=0,
            x_T=None,
        )
        decoded = model.decode_first_stage(latent)
    pixels = ((decoded[0] + 1) / 2).clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    return Image.fromarray((255 * pixels).astype("uint8"))


def main(*, device=DEVICE):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/variation.png"))
    args = parser.parse_args()
    if (args.requests is None) == (args.image is None):
        parser.error("provide either --image or --requests")
    config = json.loads(args.config.read_text())
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"image": args.image, "seed": args.seed, "output": args.output}]
    )
    model = load_model(config, device=device)
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        generate(
            model,
            request["image"],
            request["seed"],
            **config["sampling"],
            device=device,
        ).save(output)


if __name__ == "__main__":
    main()
