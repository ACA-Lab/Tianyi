"""FP16 text and timestep projections for Stable Diffusion 2.1."""

import math
from functools import lru_cache, partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project


def split_projection(weight, x):
    # Each accumulator takes alternate 32-channel groups.
    width = weight.size(1)
    indices = torch.arange(width).view(-1, 2, 32).transpose(0, 1).reshape(2, -1)
    rows = x.reshape(-1, width)
    total = sum(project(rows[:, i], weight[:, i].T) for i in indices)
    return total.view(*x.shape[:-1], len(weight))


def text_projection(layer):
    weight = layer.weight.detach().cpu()
    previous = result = None

    def forward(x):
        nonlocal previous, result
        if previous is None or not torch.equal(previous, x):
            previous = x.clone()
            result = split_projection(weight, x.cpu()).half().to(x.device)
        return result

    return forward


def frequencies():
    # CUDA divides the exponent by multiplying by the FP32 reciprocal.
    power = -math.log(10000) * torch.arange(160, dtype=torch.float32)
    return exp(power * (1 / 160))


def time_features(basis, steps):
    angles = steps.float()[:, None] * basis
    return torch.cat((angles.cos(), angles.sin()), dim=1)


def time_projection(layer):
    weight, bias = layer.weight.detach().cpu(), layer.bias.detach().cpu()
    if layer.in_features == 320:
        chunks = weight.split(128, dim=1)

        def forward(x):
            pairs = zip(x.split(128, dim=1), chunks, strict=True)
            result = sum(project(a, b.T).half().float() for a, b in pairs)
            return result.half() + bias

        return forward

    return lambda x: (split_projection(weight, x) + bias.float()).half()


def timestep_layer(op):
    # Every prompt reuses the same 50 DDIM steps.
    @lru_cache(maxsize=50)
    def compute(raw, shape, dtype, device):
        x = torch.frombuffer(bytearray(raw), dtype=dtype).view(shape)
        return op(x).to(device)

    def forward(x):
        if x.ndim == 4:
            return F.silu(x)
        return compute(
            x.cpu().contiguous().numpy().tobytes(), x.shape, x.dtype, x.device
        )

    return forward


def install(unet):
    unet.time_proj.forward = timestep_layer(partial(time_features, frequencies()))
    for name, layer in unet.named_modules():
        if name.endswith(("attn2.to_k", "attn2.to_v")):
            layer.forward = text_projection(layer)
        elif name in (
            "time_embedding.linear_1",
            "time_embedding.linear_2",
        ) or name.endswith(".time_emb_proj"):
            layer.forward = timestep_layer(time_projection(layer))
        elif name == "time_embedding.act" or (
            ".resnets." in name and name.endswith(".nonlinearity")
        ):
            layer.forward = timestep_layer(F.silu)
