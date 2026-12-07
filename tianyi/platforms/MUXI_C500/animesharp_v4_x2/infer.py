"""Upscale images with AnimeSharp V4 Fast on MetaX C500."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tianyi.models import spandrel_sr


def load_model():
    config = Path(__file__).parents[3] / "models" / "animesharp_v4_x2" / "config.json"
    return spandrel_sr.load(config)


@torch.inference_mode()
def upscale(model, image):
    pixels = np.array(image.convert("RGB"))
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to("cuda", dtype=torch.float32) / 255
    output = model(tensor)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((output * 255).round().astype(np.uint8))


if __name__ == "__main__":
    spandrel_sr.main(load_model, upscale, __doc__)
