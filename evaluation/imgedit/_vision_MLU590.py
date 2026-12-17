"""Match the BF16 reductions in the Qwen2.5-VL vision encoder used by ImgEdit."""

import ctypes
import hashlib
import math
import os
from functools import lru_cache, partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import (
    exp2,
    reciprocal,
    rsqrt,
)

_TABLES = {
    "cos": "132b902fbce23cc8f84082815acfbce4b86b925be09eedef570f548f21ed7855",
    "sin": "3f70892268bdc6c352df2cd8abf3b86c6ebc44501e3926670fee5ee94c613090",
    "positive": "59fac0fb48f8956556d53bd598b14329bdfb60aedd97a568bae10b055cc2646e",
}


@lru_cache(maxsize=3)
def table(name):
    root = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    path = root / "tianyi/a100-imgedit" / f"{name}.bin"
    data = bytearray(path.read_bytes())
    if hashlib.sha256(data).hexdigest() != _TABLES[name]:
        raise ValueError(f"Unexpected ImgEdit vision table at {path}")
    return torch.frombuffer(data, dtype=torch.float32)


_project = ctypes.CDLL("/opt/tianyi/imgedit/vision.so").project
_project.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
_project.restype = None


def multiply(x, weight, initial=None):
    x = x.float().contiguous()
    weight = weight.float().contiguous()
    rows, inner = x.shape
    width = weight.size(1)
    if x.device.type != "cpu" or weight.device.type != "cpu":
        raise ValueError("Vision matrices must be on CPU")
    if inner != len(weight) or inner % 8 or width % 8:
        raise ValueError(f"Incompatible vision matrices {x.shape}, {weight.shape}")
    output = x.new_zeros(rows, width) if initial is None else initial.contiguous()
    if (
        output.device != x.device
        or output.dtype != x.dtype
        or output.shape != (rows, width)
    ):
        raise ValueError("Invalid accumulator for ImgEdit vision projection")
    _project(inner, width, rows, x.data_ptr(), weight.data_ptr(), output.data_ptr())
    return output


def embed(layer, args, output):
    def pixels(x):
        return x.cpu().reshape(-1, 3, 392).transpose(1, 2).reshape(-1, 1176).bfloat16()

    result = multiply(pixels(args[0]), pixels(layer.proj.weight).T)
    return result.to(output)


def normalize(layer, args, output):
    x = args[0].cpu().float().reshape(-1, 1280)
    groups = x.square().view(len(x), 10, 32, 4)
    total = sum(sum(groups.unbind(1)).unbind(-1))
    while total.size(-1) > 1:
        total = total[:, ::2] + total[:, 1::2]
    norm = x * rsqrt(total * (1 / 1280) + layer.variance_epsilon)
    return (norm.bfloat16() * layer.weight.cpu()).reshape(output.shape).to(output)


def linear(layer, x):
    weight = layer.weight.cpu().T
    inner, width = weight.shape
    # Qwen's intermediate size is 3420. Pad the leading partial tile before
    # reducing the remaining groups of 32, preserving the accumulation order.
    if inner % 8:
        split = inner % 32
        pad = 8 - inner % 8
        x = torch.cat((F.pad(x[:, :split], (0, pad)), x[:, split:]), dim=1)
        weight = torch.cat((F.pad(weight[:split], (0, 0, 0, pad)), weight[split:]))
    if width % 8:
        weight = F.pad(weight, (0, -width % 8))
    result = multiply(x, weight)
    return (result[:, :width] + layer.bias.cpu().float()).bfloat16()


def project(layer, args, output):
    return linear(layer, args[0].cpu()).to(output)


def mlp(layer, args, output):
    x = args[0].cpu()
    value = F.silu(linear(layer.gate_proj, x)) * linear(layer.up_proj, x)
    return linear(layer.down_proj, value).to(output)


def rotate(q, k, cos, sin, *, positions):
    c, s = (
        table(name).view(-1, 20)[positions].reshape(-1, 1, 40)
        for name in ("cos", "sin")
    )

    def apply(x):
        a, b = x[0].cpu().float().chunk(2, dim=-1)
        left = torch.addcmul(-b * s, a, c)
        right = torch.addcmul(b * c, a, s)
        return torch.cat((left, right), dim=-1).unsqueeze(0).to(x)

    return apply(q), apply(k)


def global_exp2(x):
    # The fused subtraction can leave a small positive residual at the maximum.
    index = (x.clamp_min(0) * 2**32).long()
    return torch.where(x > 0, table("positive")[index], exp2(x))


def attend(q, k, v, global_layer):
    size = len(k)
    pad = (-size) % 64
    logits = multiply(q, F.pad(k, (0, 0, 0, pad)).T)
    logits[:, size:] = -torch.inf
    values = F.pad(v, (0, 0, 0, pad))
    scale = torch.tensor(1 / math.sqrt(80)) * torch.tensor(math.log2(math.e))
    exponent = global_exp2 if global_layer else exp2
    acc = torch.zeros(len(q), 80)
    sums = torch.zeros(len(q), 4)
    maximum = torch.full((len(q), 1), -torch.inf)
    # FlashAttention visits the last key tile first.
    for start in reversed(range(0, size, 64)):
        block = logits[:, start : start + 64]
        previous = maximum
        maximum = torch.maximum(maximum, block.amax(-1, keepdim=True))
        alpha = exponent((previous - maximum) * scale)
        probs = exponent(torch.addcmul(-maximum * scale, block, scale))
        acc = multiply(probs.bfloat16(), values[start : start + 64], acc * alpha)
        lanes = probs.view(len(q), 8, 4, 2).transpose(1, 2).flatten(-2).unbind(-1)
        sums = torch.addcmul(lanes[0], sums, alpha)
        for lane in lanes[1:]:
            sums = sums + lane
    denom = (sums[:, 0] + sums[:, 2]) + (sums[:, 1] + sums[:, 3])
    return (acc * reciprocal(denom[:, None])).bfloat16()


def attention(q, k, v, cu_q, cu_k, max_q, max_k):
    device = v.device
    offsets = cu_q.cpu().tolist()
    q, k, v = (x.cpu() for x in (q, k, v))
    output = torch.empty_like(v)
    for start, end in zip(offsets, offsets[1:]):
        for head in range(q.size(1)):
            for i in range(start, end, 1024):
                rows = slice(i, min(i + 1024, end))
                output[rows, head] = attend(
                    q[rows, head], k[start:end, head], v[start:end, head], max_q > 64
                )
    return output.to(device)


def install(model):
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as vl

    visual = model.visual
    visual.patch_embed.register_forward_hook(embed)
    for block in visual.blocks:
        block.norm1.register_forward_hook(normalize)
        block.norm2.register_forward_hook(normalize)
        block.attn.qkv.register_forward_hook(project)
        block.attn.proj.register_forward_hook(project)
        block.mlp.register_forward_hook(mlp)

    forward = visual.forward

    def encode(hidden_states, grid_thw):
        # The first frequency is one, so the first angle gives the pixel position.
        angles = visual.rot_pos_emb(grid_thw)
        windows, _ = visual.get_window_index(grid_thw)
        ordered = angles.view(-1, visual.spatial_merge_unit, 40)[windows]
        positions = ordered.reshape(-1, 2, 20)[:, :, 0].cpu().long()
        rotary = partial(rotate, positions=positions)
        with (
            patch.object(vl, "apply_rotary_pos_emb_flashatt", rotary),
            patch.object(vl, "flash_attn_varlen_func", attention),
        ):
            return forward(hidden_states, grid_thw)

    visual.forward = encode
