"""Generate unconditional 64×64 images with Serega Image 1 Mini."""

import argparse
import hashlib
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn

REPO = "JuicesAI/serega-image-1-mini"
REVISION = "464fb73148e0dd895e1836b78a6add1b8ec9ee80"
WEIGHT = "serega-image-1-mini.pt"
WEIGHT_SHA256 = "f359197028108fd64b78e3eba6c56e9cb5899b8fc8a115166b03d01d6412c645"


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(128, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, latent):
        return self.main(latent)


def load_generator(checkpoint, device="cuda"):
    checkpoint = checkpoint or Path(hf_hub_download(REPO, WEIGHT, revision=REVISION))
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError(f"Unexpected Serega checkpoint: {checkpoint}")
    model = Generator()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)["netG"]
    )
    return model.eval().to(device)


@torch.inference_mode()
def generate(model, seed, count, output):
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    for position in range(count):
        rng = torch.Generator(device="cpu").manual_seed(seed + position)
        latent = torch.randn((1, 128, 1, 1), generator=rng)
        sample = (
            model(latent.to(device))[0]
            .permute(1, 2, 0)
            .float()
            .clamp(-1, 1)
            .cpu()
            .numpy()
        )
        pixels = ((sample + 1) * 127.5).round().astype("uint8")
        Image.fromarray(pixels).save(output / f"sample-{position:03d}.png")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/serega_image_1_mini")
    )
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    generate(
        load_generator(args.checkpoint, device), args.seed, args.count, args.output_dir
    )


if __name__ == "__main__":
    main()
