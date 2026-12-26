"""Upscale RGB images with the PyTorch Real-ESRGAN General x4v3 checkpoint."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn
from torch.nn import functional as F

from tianyi.models.sr_cli import main


class SRVGGNetCompact(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
        for _ in range(32):
            layers.extend([nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)])
        layers.append(nn.Conv2d(64, 48, 3, padding=1))
        self.body = nn.Sequential(*layers)
        self.upsampler = nn.PixelShuffle(4)

    def forward(self, pixels):
        return self.upsampler(self.body(pixels)) + F.interpolate(
            pixels, scale_factor=4, mode="nearest"
        )


def load_model(device="cuda:0"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    state = torch.load(
        hf_hub_download(**checkpoint), map_location="cpu", weights_only=True
    )
    model = SRVGGNetCompact()
    model.load_state_dict(state["params"])
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    device = next(model.parameters()).device
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device) / 255
    return model(tensor).clamp(0, 1)[0].permute(1, 2, 0)


def upscale(model, image):
    pixels = predict(model, image).cpu().numpy()
    return Image.fromarray(np.rint(pixels * 255).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
