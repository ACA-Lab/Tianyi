"""Reconstruct 256 × 256 RGB images with the ImageNet VA-VAE."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from tokenizer.autoencoder import AutoencoderKL


def load_model(*, device="cuda"):
    source = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**source)
    model = AutoencoderKL(embed_dim=32, ch_mult=(1, 1, 2, 2, 4), ckpt_path=None)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved.get("state_dict", saved)
    model.load_state_dict({key: state[key] for key in model.state_dict()})
    return model.eval().to(device=device, dtype=torch.float32)


@torch.inference_mode()
def reconstruct(model, source):
    with Image.open(source) as image:
        pixels = np.asarray(image.convert("RGB")).copy()
    device = next(model.parameters()).device
    tensor = (
        torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32)
    )
    latent = model.encode(tensor / 127.5 - 1).mode()
    decoded = model.decode(latent)[0].permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray(np.clip(127.5 * decoded + 128, 0, 255).astype(np.uint8))


def main(load=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    image = reconstruct(load(), args.image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)


if __name__ == "__main__":
    main()
