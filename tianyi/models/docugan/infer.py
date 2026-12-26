"""Sample a 64 × 64 grayscale document image with DocuGAN."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn

CONFIG = Path(__file__).with_name("config.json")
LATENT_CHANNELS = 128


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [LATENT_CHANNELS, 512, 256, 128, 64, 1]
        layers = []
        for index, (inputs, outputs) in enumerate(zip(channels[:-1], channels[1:])):
            stride, padding = (1, 0) if index == 0 else (2, 1)
            layers.append(
                nn.ConvTranspose2d(inputs, outputs, 4, stride, padding, bias=False)
            )
            if outputs != 1:
                layers.extend([nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)])
        self.model = nn.Sequential(*layers, nn.Tanh())

    def forward(self, latent):
        return self.model(latent)


def load_model(*, device="cuda:0"):
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    generator = Generator()
    generator.load_state_dict(
        {
            key.removeprefix("generator."): value
            for key, value in state.items()
            if key.startswith("generator.")
        }
    )
    return generator.eval().to(device)


@torch.inference_mode()
def generate(model, seed, *, draw=None):
    shape = (1, LATENT_CHANNELS, 1, 1)
    latent = (
        draw(seed, shape, torch.float32)
        if draw
        else torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed))
    )
    generated = model(latent.to(next(model.parameters()).device))[0, 0]
    pixels = generated.add(1).div(2).clamp(0, 1).mul(255).byte().cpu().numpy()
    return Image.fromarray(pixels)


def main(*, device="cuda:0", draw=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate(load_model(device=device), args.seed, draw=draw).save(args.output)


if __name__ == "__main__":
    main()
