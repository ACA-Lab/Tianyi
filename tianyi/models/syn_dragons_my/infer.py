"""Generate a 64 × 64 dragon egg from shape, color and seed."""

import argparse
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn

REPO = "Finisha-LLM/Syn-dragonsMY"
REVISION = "7536a6572aa4c5bb3ce0d5e19c6d498ce59d7e2f"


class EggDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder_input = nn.Linear(36, 32 * 16 * 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, latent, condition):
        hidden = self.decoder_input(torch.cat([latent, condition], dim=1))
        return self.decoder(hidden.view(-1, 32, 16, 16))


def load_model():
    checkpoint = hf_hub_download(REPO, "syn_dragons_my_vae.pth", revision=REVISION)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = EggDecoder().eval()
    model.load_state_dict(
        {
            name: tensor
            for name, tensor in state.items()
            if name.startswith(("decoder.", "decoder_input."))
        }
    )
    return model


def parse_rgb(color):
    digits = color.removeprefix("#")
    if len(digits) != 6:
        raise ValueError("Use a six-digit RGB color.")
    return np.asarray(
        [int(digits[i : i + 2], 16) for i in range(0, 6, 2)], dtype=np.float32
    )


@torch.inference_mode()
def generate(model, shape, color, seed):
    rgb = parse_rgb(color) / 255.0
    condition = torch.tensor([float(shape == "oval"), *rgb], dtype=torch.float32)[None]
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn(1, 32, dtype=torch.float32, generator=generator)
    device = model.decoder_input.weight.device
    pixels = (
        model(latent.to(device), condition.to(device))[0].cpu().permute(1, 2, 0).numpy()
    )
    return Image.fromarray((pixels.clip(0, 1) * 255).round().astype(np.uint8))


def main(load_decoder=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=["round", "oval"], required=True)
    parser.add_argument("--color", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = generate(load_decoder(), args.shape, args.color, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.save(args.output)


if __name__ == "__main__":
    main()
