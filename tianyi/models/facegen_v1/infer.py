"""Generate 128 × 128 portraits with the FaceGen v1 DCGAN."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torchvision.utils import save_image


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = (128, 4096, 2048, 1024, 512, 256)
        for index, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
            stride, padding = (1, 0) if index == 0 else (2, 1)
            layers.extend(
                [
                    nn.ConvTranspose2d(inputs, outputs, 4, stride, padding, bias=False),
                    nn.BatchNorm2d(outputs),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.extend([nn.ConvTranspose2d(256, 3, 4, 2, 1, bias=False), nn.Tanh()])
        self.net = nn.Sequential(*layers)

    def forward(self, noise):
        return self.net(noise)


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = Generator().to(device)
    state = torch.load(
        hf_hub_download(**config["checkpoint"]), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model.eval()


def generate(model, seed):
    torch.manual_seed(seed)
    return model(torch.randn(1, 128, 1, 1, device="cuda"))


def main(*, device="cuda", sample=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(device)
    with torch.inference_mode():
        for position in range(args.count):
            output = sample(model, args.seed + position)
            save_image(
                output, args.output_dir / f"{position:04d}.png", normalize=True, nrow=1
            )


if __name__ == "__main__":
    main()
