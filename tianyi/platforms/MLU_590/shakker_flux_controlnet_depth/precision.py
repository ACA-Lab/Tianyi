"""Match the reduction and BF16 rounding order of the FLUX depth reference."""

import ctypes
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.kohaku_xl_epsilon.tables import RSQRT, load


def pointers(*arrays):
    return [ctypes.c_void_p(array.ctypes.data) for array in arrays]


def host_values(tensor):
    return tensor.detach().cpu().float().contiguous().numpy()


def clip_norm(module, inputs, output, *, norm, table):
    values = host_values(inputs[0])
    weight = host_values(module.weight)
    bias = host_values(module.bias)
    result = np.empty_like(values)
    norm(*pointers(values, weight, bias, table, result), values.size // 768)
    return torch.from_numpy(result).bfloat16().to(output.device)


def first_projection(module, inputs, output, *, project):
    # Before self-attention, repeated tokens have identical projection rows.
    values = host_values(inputs[0])[0]
    unique, indices = np.unique(values, axis=0, return_inverse=True)
    weight = host_values(module.weight)
    total = 0
    for start in range(0, weight.shape[1], 1408):
        block = slice(start, start + 1408)
        left = unique[:, block].copy()
        right = weight[:, block].T.copy()
        part = np.zeros_like(unique)
        project(left.shape[1], weight.shape[0], len(left), *pointers(left, right, part))
        total = torch.from_numpy(total + part).bfloat16().float().numpy()
    rows = total[indices.reshape(-1)].reshape(output.shape)
    return torch.from_numpy(rows).bfloat16().to(output.device)


def t5_projection(module, inputs, output):
    values = inputs[0][0]
    step = 1408 if module.in_features == 4096 else 3456
    total = None
    for start in range(0, module.in_features, step):
        block = slice(start, start + step)
        left = values[:, block].contiguous().float()
        right = module.weight[:, block].contiguous().float()
        part = torch.mm(left, right.t())
        total = (part if total is None else part + total.float()).bfloat16()
    return total.unsqueeze(0)


def t5_norm(module, inputs, output):
    values = inputs[0].float()
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    return (values * scale).bfloat16() * module.weight


def conv_with_bias(module, values, weight, bias):
    result = F.conv2d(
        values,
        weight,
        None,
        module.stride,
        module.padding,
        module.dilation,
        module.groups,
    )
    return result + bias.reshape(1, -1, 1, 1)


def install(pipe):
    table = load(RSQRT, torch.float32, "cpu").numpy()
    norm = ctypes.CDLL("/opt/tianyi/flux_clip_norm.so").clip_norm
    project = ctypes.CDLL("/opt/tianyi/wan_causvid.so").project
    norm.restype = project.restype = None
    for module in pipe.text_encoder.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.register_forward_hook(partial(clip_norm, norm=norm, table=table))

    encoder = pipe.text_encoder_2.encoder
    for index, block in enumerate(encoder.block):
        attention = block.layer[0].SelfAttention
        for layer in (attention.q, attention.k, attention.v):
            hook = (
                t5_projection if index else partial(first_projection, project=project)
            )
            layer.register_forward_hook(hook)
        attention.o.register_forward_hook(t5_projection)
        block.layer[1].DenseReluDense.wo.register_forward_hook(t5_projection)
        for layer in block.layer:
            layer.layer_norm.register_forward_hook(t5_norm)
    encoder.final_layer_norm.register_forward_hook(t5_norm)

    for module in pipe.vae.modules():
        if (
            isinstance(module, torch.nn.Conv2d)
            and module.bias is not None
            and module.kernel_size == (3, 3)
            and module.stride == (1, 1)
        ):
            module._conv_forward = partial(conv_with_bias, module)
