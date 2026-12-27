"""Generate unconditional 64×64 paintings with the HugGAN ArtGAN model."""

import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(100, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
        ]
        for source, target in ((512, 256), (256, 128), (128, 64)):
            layers.extend(
                [
                    nn.ConvTranspose2d(source, target, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(target),
                    nn.ReLU(True),
                ]
            )
        layers.extend([nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False), nn.Tanh()])
        self.main = nn.Sequential(*layers)

    def forward(self, latent):
        return self.main(latent)


def load_generator(checkpoint):
    # The release serialized the entire module under its original script name.
    with torch.serialization.safe_globals(
        [
            (Generator, "__main__.Generator"),
            set,
            nn.Sequential,
            nn.ConvTranspose2d,
            nn.BatchNorm2d,
            nn.ReLU,
            nn.Tanh,
        ]
    ):
        return torch.load(checkpoint, map_location="cpu", weights_only=True).eval()


@torch.inference_mode()
def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    checkpoint = hf_hub_download(
        "huggan/ArtGAN",
        "ArtGAN.pt",
        revision="6fdbe9b277300fee0b593cdfb1f68a7b8ca6d627",
    )
    torch.set_num_threads(4)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model = load_generator(checkpoint).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, args.count, 128):
        indices = range(start, min(start + 128, args.count))
        noise = [
            torch.randn(
                (100, 1, 1), generator=torch.Generator().manual_seed(args.seed + i)
            )
            for i in indices
        ]
        images = model(torch.stack(noise).to(device)).float().clamp(-1, 1)
        pixels = ((images + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1)
        for index, image in zip(indices, pixels.cpu().numpy(), strict=True):
            Image.fromarray(image).save(args.output_dir / f"{index:05d}.png")


if __name__ == "__main__":
    main()
