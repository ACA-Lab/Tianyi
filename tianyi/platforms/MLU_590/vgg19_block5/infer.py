"""Extract VGG19 block5_pool embeddings on MLU590."""

import hashlib
import json
from math import prod
from pathlib import Path

import numpy as np
import simplejpeg
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn

from tianyi.models.image_features import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/vgg19_block5"
LAYOUT = Path(__file__).with_name("weights.json")
BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def sample_coordinates(size):
    # TensorFlow's default bilinear resize maps output pixel centers to the input.
    position = (np.arange(128, dtype=np.float32) + 0.5) * (size / 128) - 0.5
    lower = np.floor(position).astype(np.intp)
    return (
        lower.clip(0, size - 1),
        (lower + 1).clip(0, size - 1),
        position - lower.astype(np.float32),
    )


def preprocess(path):
    data = path.read_bytes()
    if simplejpeg.is_jpeg(data):
        pixels = simplejpeg.decode_jpeg(data, colorspace="RGB", fastdct=True)
    else:
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
    pixels = pixels.astype(np.float32)
    y0, y1, dy = sample_coordinates(pixels.shape[0])
    x0, x1, dx = sample_coordinates(pixels.shape[1])
    a = pixels[y0[:, None], x0]
    b = pixels[y1[:, None], x0]
    top = a + (pixels[y0[:, None], x1] - a) * dx[None, :, None]
    bottom = b + (pixels[y1[:, None], x1] - b) * dx[None, :, None]
    rgb = top + (bottom - top) * dy[:, None, None]
    return rgb[..., ::-1] - BGR_MEAN


def read_tensor(data, spec):
    offset, shape = spec
    return np.frombuffer(data, dtype="<f4", count=prod(shape), offset=offset).reshape(
        shape
    )


def load_model():
    source = json.loads((MODEL / "config.json").read_text())["weights"]
    checkpoint = hf_hub_download(
        source["repo_id"],
        filename="variables/variables.data-00000-of-00001",
        revision=source["revision"],
    )
    data = Path(checkpoint).read_bytes()
    layout = json.loads(LAYOUT.read_text())
    if hashlib.sha256(data).hexdigest() != layout["sha256"]:
        raise ValueError("Unexpected VGG19 TensorFlow weights")

    layers = []
    for block, count in enumerate((2, 2, 4, 4, 4), 1):
        for convolution in range(1, count + 1):
            params = layout["layers"][f"block{block}_conv{convolution}"]
            kernel = read_tensor(data, params["kernel"])
            bias = read_tensor(data, params["bias"])
            _, _, in_channels, out_channels = kernel.shape
            layer = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            with torch.no_grad():
                layer.weight.copy_(
                    torch.from_numpy(kernel.transpose(3, 2, 0, 1).copy())
                )
                layer.bias.copy_(torch.from_numpy(bias.copy()))
            layers.extend((layer, nn.ReLU()))
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers).eval().to("mlu:0")


@torch.inference_mode()
def encode(paths):
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.set_num_threads(4)
    model = load_model()
    features = []
    for path in paths:
        image = torch.from_numpy(preprocess(path)[None]).to("mlu:0")
        output = model(image.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        features.append(output.cpu().numpy().reshape(-1))
    embeddings = np.stack(features)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


if __name__ == "__main__":
    run_cli(encode, __doc__)
