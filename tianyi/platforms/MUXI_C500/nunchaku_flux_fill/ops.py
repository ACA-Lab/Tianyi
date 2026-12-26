"""Run Nunchaku FLUX group-64 INT4 projections on MetaX C500."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500.nunchaku_qwen_image.ops import (
    unpack_awq_weight,
    unpack_svdq_scale,
    unpack_svdq_weight,
)


@triton.jit
def _dot(
    x,
    w,
    xs,
    ws,
    out,
    rows,
    width: tl.constexpr,
    depth: tl.constexpr,
    round_dot: tl.constexpr,
):
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    acc = tl.zeros((64, 64), dtype=tl.float32)
    for group in range(depth // 64):
        k = group * 64 + tl.arange(0, 64)
        a = tl.load(x + i[:, None] * depth + k[None, :], i[:, None] < rows, other=0)
        b = tl.load(w + j[:, None] * depth + k[None, :])
        dot = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
        if round_dot:
            # Qwen Edit 2509 rounds the integer dot before applying the scales.
            dot = dot.to(tl.bfloat16)
        sx = tl.load(xs + i * (depth // 64) + group, i < rows, other=0).to(tl.float32)
        sw = tl.load(ws + j * (depth // 64) + group).to(tl.float32)
        # FLUX rounds the scale product and the accumulator after each group.
        gain = (sx[:, None] * sw[None, :]).to(tl.bfloat16).to(tl.float32)
        acc = (acc + dot.to(tl.float32) * gain).to(tl.bfloat16).to(tl.float32)
    tl.store(out + i[:, None] * width + j[None, :], acc, i[:, None] < rows)


def product(x, weight, scales, weight_scales, *, round_dot=False):
    rows, depth = x.shape
    width = weight.shape[0]
    out = x.new_empty((rows, width), dtype=torch.bfloat16)
    _dot[(triton.cdiv(rows, 64), width // 64)](
        x,
        weight,
        scales,
        weight_scales,
        out,
        rows,
        width,
        depth,
        round_dot,
        num_stages=1,
        num_warps=4,
    )
    return out


def prepare_svdq(layer, packer):
    width, depth = layer.out_features, layer.in_features
    if width % 64 or depth % 64 or layer.group_size != 64:
        raise ValueError("FLUX INT4 requires complete 64-channel groups")
    weight = unpack_svdq_weight(layer.qweight, packer)
    down = packer.unpack_lowrank_weight(layer.proj_down, down=True)
    up = packer.unpack_lowrank_weight(layer.proj_up, down=False)
    buffers = {
        "integer": weight.to(torch.int8),
        "scales": unpack_svdq_scale(layer.wscales, width, packer),
        "smooth": unpack_svdq_scale(layer.smooth_factor, depth, packer).reshape(depth),
        "down": down.T.float(),
        "up": up.T.float(),
    }
    if layer.bias is not None:
        buffers["unpacked_bias"] = unpack_svdq_scale(layer.bias, width, packer).reshape(
            width
        )
    for name, value in buffers.items():
        layer.register_buffer(name, value.contiguous(), persistent=False)


def prepare_awq(layer):
    width, depth = layer.out_features, layer.in_features
    weight = unpack_awq_weight(layer.qweight, width, depth).reshape(width, -1, 64)
    values = torch.addcmul(
        layer.wzeros.T[:, :, None].float(),
        weight.float(),
        layer.wscales.T[:, :, None].float(),
    )
    layer.register_buffer(
        "awq_weight",
        values.bfloat16().view(width, depth).contiguous(),
        persistent=False,
    )


def svdq_forward(self, x):
    flat = x.reshape(-1, self.in_features)
    # Only the quantized branch receives the post-GELU shift.
    shifted = (flat + 0.171875).bfloat16() if self.act_unsigned else flat
    groups = (
        (shifted.float() / self.smooth.float())
        .bfloat16()
        .reshape(len(flat), -1, 64)
        .float()
    )
    limit = 15 if self.act_unsigned else 7
    scales = groups.abs().amax(-1) * (1.0 / limit)
    inverse = torch.where(scales > 0, scales.reciprocal(), 0.0)
    codes = (
        (groups * inverse[:, :, None])
        .round()
        .clamp(0 if self.act_unsigned else -8, limit)
    )
    result = product(
        codes.to(torch.int8).reshape_as(flat).contiguous(),
        self.integer,
        scales.bfloat16().contiguous(),
        self.scales,
    )
    if self.bias is not None:
        result = result + self.unpacked_bias
    low = flat.float() @ self.down
    if self.act_unsigned:
        low = low.bfloat16().float()
    output = torch.addmm(result.float(), low, self.up).bfloat16()
    return output.view(*x.shape[:-1], self.out_features)


def awq_forward(self, x):
    values = (self.awq_weight * x).sum(dim=-1, dtype=torch.float32)
    return values.bfloat16().unsqueeze(0) + self.bias


def gelu_mlp(x, fc1, fc2):
    return fc2(F.gelu(fc1(x).float(), approximate="tanh").bfloat16())


def qkv_rotary(x, projection, norm_q, norm_k, rotary):
    q, k, v = projection(x).chunk(3, dim=-1)
    sin, cos = rotary[:, : x.shape[1]].squeeze(-2).unbind(-1)
    sin, cos = sin.unsqueeze(2), cos.unsqueeze(2)

    def rotate(values, norm):
        heads = norm(values.reshape(*values.shape[:2], -1, 128)).float()
        even, odd = heads[..., ::2], heads[..., 1::2]
        pairs = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
        return pairs.flatten(2).to(values.dtype)

    return torch.cat((rotate(q, norm_q), rotate(k, norm_k), v), dim=-1)
