"""Run the four ESPCN convolutions and 3× pixel shuffle in FP32."""

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from tianyi.models.keras_espcn import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

upscale = infer.upscale
to_image = infer.to_image


def load_layers(root):
    # The pinned SavedModel stores each HWIO kernel immediately before its bias.
    data = (root / "variables/variables.data-00000-of-00001").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "90f6ee1041cb64873f2a8338620ee628bee09d2be829f867b33b0942d97c1c19"
    ):
        raise ValueError("Unexpected ESPCN checkpoint layout")
    offset = 0

    def tensor(*shape):
        nonlocal offset
        array = np.frombuffer(data, "<f4", math.prod(shape), offset).reshape(shape)
        offset += array.nbytes
        return torch.from_numpy(array.copy()).to("npu:0")

    layers = []
    for size, inputs, outputs in ((5, 1, 64), (3, 64, 64), (3, 64, 32), (3, 32, 9)):
        kernel = tensor(size, size, inputs, outputs).permute(3, 2, 0, 1).contiguous()
        layers.append((kernel, tensor(outputs)))
    return layers


@contextmanager
def load_model():
    use_fp32()
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    layers = load_layers(Path(snapshot_download(**config["snapshot"])))

    @torch.inference_mode()
    def predict(pixels):
        value = torch.from_numpy(pixels).permute(0, 3, 1, 2).to("npu:0")
        for kernel, bias in layers:
            value = F.relu(F.conv2d(value, kernel, bias, padding=kernel.shape[-1] // 2))
        return F.pixel_shuffle(value, 3).permute(0, 2, 3, 1).cpu().numpy()

    yield predict


if __name__ == "__main__":
    infer.main(load_model)
