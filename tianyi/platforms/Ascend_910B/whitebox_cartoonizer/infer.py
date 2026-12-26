"""Apply the White-box Cartoonizer SavedModel with FP32 NPU convolutions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.whitebox_cartoonizer import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def weights(root, device):
    index = json.load(open(Path(__file__).with_name("checkpoint_index.json")))
    raw = (root / "variables/variables.data-00000-of-00001").read_bytes()
    params = {}
    for name, row in index.items():
        shape = row["shape"]
        data = np.frombuffer(raw, np.float32, np.prod(shape), row["offset"]).reshape(
            shape
        )
        if hashlib.sha256(data.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected SavedModel tensor {name}")
        if data.ndim == 4:
            data = data.transpose(3, 2, 0, 1)
        params[name.removeprefix("generator/")] = torch.from_numpy(data.copy()).to(
            device
        )
    return params


def upsample(x):
    # TF ResizeBilinear, align_corners=False and half_pixel_centers=False.
    xr = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), 3)
    x = torch.stack((x, (x + xr) * 0.5), 4).flatten(3, 4)
    xb = torch.cat((x[:, :, 1:, :], x[:, :, -1:, :]), 2)
    return torch.stack((x, (x + xb) * 0.5), 3).flatten(2, 3)


def cartoon(x, p):
    def conv(x, key, active=True, down=False):
        if isinstance(key, int):
            key = "Conv" + ("_" + str(key) if key else "")
        k, b = p[key + "/weights"], p[key + "/biases"]
        if down:
            x = F.pad(x, (0, 1, 0, 1))
        out = F.conv2d(
            x, k, b, stride=2 if down else 1, padding=0 if down else k.size(2) // 2
        )
        return F.leaky_relu(out, 0.2) if active else out

    a = conv(x, 0)
    b = conv(conv(a, 1, down=True), 2)
    z = conv(conv(b, 3, down=True), 4)
    for i in range(4):
        z = z + conv(conv(z, f"block_{i}/conv1"), f"block_{i}/conv2", False)
    z = conv(conv(upsample(conv(z, 5)) + b, 6), 7)
    y = conv(conv(upsample(z) + a, 8), 9, False)
    kernel = torch.full((3, 1, 3, 3), 1 / 9, dtype=x.dtype, device=x.device)

    def filt(t):
        return F.conv2d(t, kernel, padding=1, groups=3)

    norm = filt(torch.ones_like(x))

    def mean(t):
        return filt(t) / norm

    mx, my = mean(x), mean(y)
    slope = (mean(x * y) - mx * my) / (mean(x * x) - mx * mx + 0.005)
    return mean(slope) * x + mean(my - slope * mx)


def load_pipeline(config):
    use_fp32()
    root = Path(snapshot_download(**config["snapshot"]))
    params = weights(root, "npu:0")

    @torch.inference_mode()
    def predict(inputs):
        x = torch.from_numpy(inputs).permute(0, 3, 1, 2).contiguous().to("npu:0")
        return cartoon(x, params).permute(0, 2, 3, 1).cpu().numpy()

    return predict


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
