"""Run a DAT super-resolution checkpoint with Spandrel on MLU590."""

import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from PIL import Image
from spandrel import ModelLoader


def load_dat(checkpoint):
    weights = hf_hub_download(**checkpoint)
    return ModelLoader().load_from_file(weights).model.float().eval().to("mlu:0")


@torch.inference_mode()
def upscale(model, image):
    tensor = (
        torch.from_numpy(np.asarray(image.convert("RGB")).copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .div_(255)
        .to("mlu:0")
    )
    pixels = model(tensor)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((pixels * 255).round().astype(np.uint8))
