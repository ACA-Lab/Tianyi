"""Load a fixed-style CartoonGAN generator and apply the author's RGB/BGR preprocessing."""

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms import ToPILImage, ToTensor

from .network import Transformer


def load_pipeline(config, *, device="cuda:0"):
    weights = hf_hub_download(**config["checkpoint"])
    model = Transformer()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.inference_mode()
def edit(model, request, sampling):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB")
    limit = sampling["max_dimension"]
    if max(image.size) > limit:
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    bgr = np.asarray(image)[:, :, [2, 1, 0]]
    inputs = -1 + 2 * ToTensor()(bgr).unsqueeze(0)
    generated = model(inputs.to(next(model.parameters()).device))[0]
    rgb = generated[[2, 1, 0], :, :].cpu().float() * 0.5 + 0.5
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    ToPILImage()(rgb).save(output)
