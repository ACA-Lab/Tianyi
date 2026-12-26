"""Upscale grayscale images with Keras ESPCN on MLU590."""

import hashlib
import json
from contextlib import contextmanager
from math import prod
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from torch import nn

from tianyi.models.keras_espcn import infer
from tianyi.models.keras_espcn.infer import to_image as to_image
from tianyi.models.keras_espcn.infer import upscale as upscale

LAYOUT = Path(__file__).with_name("weights.json")
DEVICE = torch.device("mlu:0")


def tensor(data, offset, shape):
    return np.frombuffer(data, dtype="<f4", count=prod(shape), offset=offset).reshape(
        shape
    )


@contextmanager
def load_model():
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    repo = config["snapshot"]
    weights = hf_hub_download(
        repo["repo_id"],
        filename="variables/variables.data-00000-of-00001",
        revision=repo["revision"],
    )
    data = Path(weights).read_bytes()
    layout = json.loads(LAYOUT.read_text())
    if hashlib.sha256(data).hexdigest() != layout["sha256"]:
        raise ValueError("Unexpected TensorFlow checkpoint data")

    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    layers = []
    for convolution in layout["layers"]:
        hwio = tensor(data, *convolution["kernel"])
        bias = tensor(data, *convolution["bias"])
        size, _, channels, filters = hwio.shape
        layer = nn.Conv2d(channels, filters, size, padding=size // 2)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(hwio.transpose(3, 2, 0, 1).copy()))
            layer.bias.copy_(torch.from_numpy(bias.copy()))
        layers.extend([layer, nn.ReLU()])
    model = nn.Sequential(*layers, nn.PixelShuffle(3)).to(DEVICE).eval()

    @torch.inference_mode()
    def predict(images):
        x = torch.from_numpy(images).to(DEVICE).permute(0, 3, 1, 2)
        return model(x).permute(0, 2, 3, 1).cpu().numpy()

    yield predict


if __name__ == "__main__":
    infer.main(load_model)
