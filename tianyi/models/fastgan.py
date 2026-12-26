"""Generate unconditional images with the HugGAN FastGAN generator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggan_fastgan.models import Generator
from huggingface_hub import hf_hub_download
from PIL import Image


def load_generator(config):
    model_path = hf_hub_download(
        config["repo_id"], "pytorch_model.bin", revision=config["revision"]
    )
    model = Generator(in_channels=256, out_channels=3)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def save_image(image, path):
    pixels = image[0].float().cpu().permute(1, 2, 0).numpy()
    rgb = np.clip((pixels + 1) * 127.5, 0, 255).astype("uint8")
    Image.fromarray(rgb).save(path)


@torch.inference_mode()
def generate(config, output, count, seed):
    model = load_generator(config).cuda()
    output.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        torch.manual_seed(seed + index)
        latent = torch.randn(1, 256, 1, 1, device="cuda")
        image, _ = model(latent)
        save_image(image, output / f"{index:04d}.png")


def run_cli(config_path, generate_images=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(config_path.read_text())
    generate_images(config, args.output_dir, args.count, args.seed)
