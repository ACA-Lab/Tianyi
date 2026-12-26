"""Nunchaku group-64 INT4 projections for Qwen-Image-Edit."""

import torch
from torch import nn

from tianyi.platforms.MUXI_C500.nunchaku_flux_fill.ops import product
from tianyi.platforms.MUXI_C500.nunchaku_qwen_image.ops import unpack_awq_weight


def unpack_weight(packed):
    rows, width = packed.shape
    columns = width * 2
    words = packed.view(torch.int32).flatten()
    codes = ((words[:, None] >> torch.arange(0, 32, 4, dtype=torch.int32)) & 15).to(
        torch.int8
    )
    # Restore the 128 x 64 tiles in output-channel order.
    tiles = codes.view(rows // 128, columns // 64, 1, 8, 8, 4, 2, 2, 1, 8)
    codes = tiles.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).reshape(rows, columns)
    return (codes ^ 8) - 8


def unpack_scale(packed):
    groups, rows = packed.shape
    tiles = packed.view(rows // 128, groups, 1, 8, 4, 2, 2)
    return tiles.permute(0, 2, 3, 5, 4, 6, 1).reshape(rows, groups).contiguous()


def unpack_projection(packed, down):
    channels, rank = packed.shape
    tiles = packed.view(channels // 16, rank // 16, 8, 4, 2, 2, 2)
    tiles = tiles.permute(0, 1, 4, 2, 5, 3, 6).reshape(
        channels // 16, rank // 16, 16, 16
    )
    if down:
        return tiles.permute(1, 2, 0, 3).reshape(rank, channels).T.float().contiguous()
    return tiles.permute(0, 2, 1, 3).reshape(channels, rank).T.float().contiguous()


class SVDQLinear(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.unsigned = name.endswith("_mlp.net.2")
        self.register_buffer(
            "weight", unpack_weight(state.pop(name + ".qweight")), persistent=False
        )
        self.register_buffer(
            "scales", unpack_scale(state.pop(name + ".wscales")), persistent=False
        )
        smooth = state.pop(name + ".smooth_factor")
        state.pop(name + ".smooth_factor_orig")
        self.register_buffer(
            "smooth", unpack_scale(smooth[None]).flatten(), persistent=False
        )
        self.register_buffer(
            "down",
            unpack_projection(state.pop(name + ".proj_down"), True),
            persistent=False,
        )
        self.register_buffer(
            "up",
            unpack_projection(state.pop(name + ".proj_up"), False),
            persistent=False,
        )
        bias = state.pop(name + ".bias", None)
        self.register_buffer(
            "bias",
            unpack_scale(bias[None]).flatten().float() if bias is not None else None,
            persistent=False,
        )

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        # Only the quantized branch shifts the post-GELU activations.
        shifted = flat + 0.171875 if self.unsigned else flat
        groups = (shifted / self.smooth).view(len(flat), -1, 64).float()
        limit = 15 if self.unsigned else 7
        scale = groups.abs().amax(-1, keepdim=True) * (1.0 / limit)
        inverse = torch.where(scale > 0, scale.reciprocal(), 0.0)
        codes = (groups * inverse).round().clamp(0 if self.unsigned else -7, limit)
        output = product(
            codes.to(torch.int8).reshape_as(flat).contiguous(),
            self.weight,
            scale.squeeze(-1).bfloat16().contiguous(),
            self.scales,
        )
        low = flat.float() @ self.down
        if self.unsigned:
            low = low.bfloat16().float()
        if self.bias is not None:
            output = (output.float() + self.bias).bfloat16()
        return (output.float() + low @ self.up).bfloat16().view(*x.shape[:-1], -1)


class Modulation(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        scales = state.pop(name + ".wscales").T
        zeros = state.pop(name + ".wzeros").T
        rows, groups = scales.shape
        codes = unpack_awq_weight(state.pop(name + ".qweight"), rows, groups * 64)
        weight = (
            codes.view(rows, groups, 64).float() * scales.float()[:, :, None]
            + zeros.float()[:, :, None]
        )
        self.register_buffer(
            "weight", weight.bfloat16().view(rows, -1), persistent=False
        )
        self.register_buffer("bias", state.pop(name + ".bias"), persistent=False)

    def forward(self, x):
        output = (self.weight * x).sum(1, dtype=torch.float32).bfloat16() + self.bias
        return output.view(1, -1, 6).transpose(1, 2).reshape(1, -1)
