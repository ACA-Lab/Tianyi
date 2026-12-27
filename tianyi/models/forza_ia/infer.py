"""Generate a 64-pixel drawing with the Forza-ia VAE decoder."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn

CONFIG = Path(__file__).with_name("config.json")


class DrawingDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.decoder_input = nn.Linear(latent_dim, 256 * 16)
        channels = (256, 128, 64, 32, 3)
        layers = []
        for source, target in zip(channels, channels[1:]):
            layers.extend(
                (
                    nn.ConvTranspose2d(source, target, 4, stride=2, padding=1),
                    nn.Tanh() if target == 3 else nn.ReLU(),
                )
            )
        self.decoder = nn.Sequential(*layers)

    def forward(self, latent):
        return self.decoder(self.decoder_input(latent).reshape(-1, 256, 4, 4))


def load_decoder(device="cuda"):
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DrawingDecoder(config["latent_dim"])
    model.load_state_dict({key: state[key] for key in model.state_dict()})
    return model.eval().to(device)


@torch.inference_mode()
def generate_drawing(model, seed, output):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn((1, model.latent_dim), generator=generator)
    output_image = model(latent.to(model.decoder_input.weight.device))[0]
    pixels = ((output_image.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels.cpu().numpy()).save(output)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate_drawing(load_decoder(device), args.seed, args.output)


if __name__ == "__main__":
    main()
