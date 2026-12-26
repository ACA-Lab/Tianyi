import hashlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tianyi.platforms.Ascend_910B.lowlight import main


def load(root):
    # Fixed TF checkpoint stores 14 contiguous tensors in layer order.
    # Layout verified byte for byte against TF's extracted HWIO arrays.
    data = (root / "variables/variables.data-00000-of-00001").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "739f6b45a7ecbca03ff12d5c239d380b29db6be755ce2e76439783a6fd012925"
    ):
        raise ValueError("Unexpected Zero-DCE checkpoint")
    offset = 0
    weights = []
    for i, inputs in enumerate([3, 32, 32, 32, 64, 64, 64]):
        outputs = 24 if i == 6 else 32
        count = 9 * inputs * outputs
        raw = np.frombuffer(data, "<f4", count, offset).reshape(3, 3, inputs, outputs)
        offset += 4 * count
        bias = np.frombuffer(data, "<f4", outputs, offset)
        offset += 4 * outputs
        kernel = torch.from_numpy(raw.transpose(3, 2, 0, 1).copy()).to("npu:0")
        weights.append((kernel, torch.from_numpy(bias.copy()).to("npu:0")))
    assert offset == 317664
    return weights


def enhance(image, weights):
    x = torch.from_numpy(image.transpose(2, 0, 1)[None].copy()).to("npu:0")
    hidden = [x]
    for i, (kernel, bias) in enumerate(weights):
        inp = hidden[-1] if i < 4 else torch.cat((hidden[-1], hidden[7 - i]), 1)
        result = F.conv2d(inp, kernel, bias, padding=1)
        if i < 6:
            hidden.append(F.relu(result))
    for curve in result.tanh().chunk(8, dim=1):
        x = x + curve * (x.square() - x)
    rgb = x[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((rgb * 255).astype(np.uint8))


if __name__ == "__main__":
    main("keras_zero_dce", load, enhance)
