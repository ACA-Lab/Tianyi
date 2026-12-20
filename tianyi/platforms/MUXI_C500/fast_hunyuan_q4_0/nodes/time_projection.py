"""Match HunyuanVideo's BF16 time projection on an AVX-512 host."""

import ctypes
import json
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.ldm.hunyuan_video.model import HunyuanVideo

NODE_CLASS_MAPPINGS = {}
project = ctypes.CDLL("/opt/tianyi/hunyuan-video.so").project_time
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
project.restype = None

# FP32 values of exp(-log(10000) * arange(128) / 128) on A100.
# One ULP in a frequency can change the BF16 embedding at large timesteps.
FREQUENCIES = torch.tensor(
    json.loads(Path(__file__).with_name("frequencies.json").read_text()),
    dtype=torch.float32,
    device="cpu",
)


def partial_products(x, weight, groups, block):
    def split(tensor):
        rows = len(tensor)
        return (
            tensor.cpu()
            .reshape(rows, -1, groups, block)
            .permute(2, 0, 1, 3)
            .reshape(groups, rows, -1)
            .float()
        )

    inputs = split(x).contiguous()
    kernels = split(weight).transpose(1, 2).contiguous()
    output = torch.empty(groups, len(x), len(weight), dtype=torch.float32, device="cpu")
    for a, b, c in zip(inputs, kernels, output):
        project(a.data_ptr(), b.data_ptr(), c.data_ptr(), len(x), a.size(1))
    return output


def project_time(layer, timesteps, x):
    angles = timesteps.cpu().float()[:, None] * FREQUENCIES
    embedding = torch.cat([angles.cos(), angles.sin()], dim=1).to(x.dtype)
    weight, bias = layer.in_layer.cast_bias_weight(x)
    parts = partial_products(embedding, weight, 4, 64)
    # Round the four partial sums before adding the BF16 bias.
    hidden = parts.bfloat16().float().sum(0).bfloat16() + bias.cpu()
    hidden = layer.silu(hidden.to(x.device))
    weight, bias = layer.out_layer.cast_bias_weight(hidden)
    parts = partial_products(hidden, weight, 2, 32)
    return (parts.sum(0) + bias.cpu().float()).to(x)


forward = HunyuanVideo.forward_orig


@wraps(forward)
def forward_with_time(
    self, img, img_ids, txt, txt_ids, txt_mask, timesteps, *args, **kwargs
):
    def embed(x):
        return project_time(self.time_in, timesteps, x)

    with patch.object(self.time_in, "forward", embed):
        return forward(
            self, img, img_ids, txt, txt_ids, txt_mask, timesteps, *args, **kwargs
        )


HunyuanVideo.forward_orig = forward_with_time
