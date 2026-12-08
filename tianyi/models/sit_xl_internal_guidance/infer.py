"""Sample SiT-XL/2 with the author's Internal Guidance SDE."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
from internal_guidance.models.sit import SiT_XL_2
from internal_guidance.samplers import euler_maruyama_ig_sampler
from PIL import Image

from tianyi.models.imagenet_sampling import main as sample_classes


def load_model(*, device):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    sampling = config["sampling"]
    model = SiT_XL_2(use_cfg=sampling["cfg_scale"] > 1, **config["architecture"])
    path = hf_hub_download(**config["model"])
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["ema"], strict=True)
    del checkpoint
    vae_source = config["vae"]
    vae = (
        AutoencoderKL.from_pretrained(
            vae_source["repo_id"], revision=vae_source["revision"], use_safetensors=True
        )
        .to(device)
        .eval()
    )
    return model.to(device).eval(), vae, sampling


@torch.inference_mode()
def generate(model, vae, sampling, *, label, seed, device):
    torch.manual_seed(seed)
    latent = torch.randn(1, model.in_channels, 32, 32, device=device)
    labels = torch.tensor([label], dtype=torch.long, device=device)
    sample = euler_maruyama_ig_sampler(
        model=model, latents=latent, y=labels, **sampling
    ).float()
    scale = torch.tensor([0.18215] * 4, device=device).view(1, 4, 1, 1)
    sample = vae.decode(sample / scale).sample
    return (
        torch.clamp(255.0 * (sample + 1) / 2, 0, 255)
        .permute(0, 2, 3, 1)
        .to("cpu", dtype=torch.uint8)
        .numpy()[0]
    )


def save(image, output):
    Image.fromarray(image).save(output)


def main(device="cuda"):
    sample_classes(
        partial(load_model, device=device),
        partial(generate, device=device),
        __doc__,
        save=save,
    )


if __name__ == "__main__":
    main()
