"""Reconstruct an image with the ImageNet f16 VQGAN on MLU590."""

import json
from importlib.resources import files
from pathlib import Path

import msgpack
import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from PIL import Image
from torch import nn

from tianyi.models.sr_cli import main
from tianyi.models.vqgan_imagenet_f16_16384.preprocess import fit

from .model import VQModel


def decode_array(code, data):
    if code != 1:
        raise ValueError(f"Unexpected extension {code} in the Flax VQGAN weights")
    shape, dtype, buffer = msgpack.unpackb(data, raw=True)
    return np.frombuffer(buffer, dtype=np.dtype(dtype)).reshape(shape)


def load_flax_weights(model, path):
    tree = msgpack.unpackb(path.read_bytes(), ext_hook=decode_array, raw=False)
    weights = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, (nn.Conv2d, nn.GroupNorm, nn.Embedding)):
            continue
        source = tree
        for key in name.split("."):
            source = source[key]
        if isinstance(layer, nn.Conv2d):
            # Flax kernels are HWIO and torch kernels are OIHW.
            weight = source["kernel"].transpose(3, 2, 0, 1)
        elif isinstance(layer, nn.GroupNorm):
            weight = source["scale"]
        else:
            weight = source["embedding"]["embedding"]
        weights[f"{name}.weight"] = torch.from_numpy(weight.copy())
        if not isinstance(layer, nn.Embedding):
            weights[f"{name}.bias"] = torch.from_numpy(source["bias"].copy())
    model.load_state_dict(weights)


def load_model():
    config = files("tianyi.models.vqgan_imagenet_f16_16384") / "config.json"
    snapshot = json.loads(config.read_text())["model"]
    path = Path(snapshot_download(**snapshot))
    model = VQModel(json.loads((path / "config.json").read_text()))
    load_flax_weights(model, path / "flax_model.msgpack")
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return model.to("mlu:0").eval()


@torch.inference_mode()
def reconstruct(model, image):
    pixels = np.asarray(fit(image), dtype=np.float32) / 255
    inputs = torch.from_numpy(pixels[None]).permute(0, 3, 1, 2).to("mlu:0")
    codes = model.encode(inputs)
    output = model.decode_code(codes)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((output.clip(0, 1) * 255).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, reconstruct, __doc__)
