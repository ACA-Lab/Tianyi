"""Run full-frame Spandrel super-resolution on MetaX C500."""

import numpy as np
import torch
from PIL import Image


@torch.inference_mode()
def upscale(model, image):
    pixels = np.array(image.convert("RGB"))
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to("cuda", dtype=torch.float32) / 255
    output = model(tensor)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((output * 255).round().astype(np.uint8))
