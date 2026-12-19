"""SVDQuant linear layers for the rank-32 INT4 SDXL UNet."""

import torch
from torch import nn

from tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.mlu_weight_layout import (
    unpack_int4_weight,
    unpack_lowrank,
    unpack_scale,
)


def quantize(x, smooth):
    groups = (x.float() / smooth.float()).bfloat16().reshape(x.shape[0], -1, 64)
    peak = groups.abs().amax(dim=-1).float()
    scale = peak * (1.0 / 7.0)
    # Zero groups keep their zero scale and quantize to zero.
    inverse = 1.0 / torch.where(peak == 0, torch.ones_like(scale), scale)
    values = torch.round(groups.float() * inverse.unsqueeze(-1)).clamp(-8, 7)
    return values.to(torch.int8), scale.bfloat16()


class Int4Linear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        if (
            layer.precision != "int4"
            or layer.group_size != 64
            or layer.rank != 32
            or layer.act_unsigned
        ):
            raise ValueError("Expected signed INT4 with group size 64 and rank 32")

        self.in_features = k = layer.in_features
        self.out_features = n = layer.out_features
        self.register_buffer("weight", unpack_int4_weight(layer.qweight))
        self.register_buffer("scale", unpack_scale(layer.wscales, n, k // 64))
        self.register_buffer(
            "smooth", unpack_scale(layer.smooth_factor, k, 1).flatten()
        )
        self.register_buffer("down", unpack_lowrank(layer.proj_down, True))
        self.register_buffer("up", unpack_lowrank(layer.proj_up, False))
        bias = None if layer.bias is None else unpack_scale(layer.bias, n, 1).flatten()
        self.register_buffer("bias", bias)

    def forward(self, x, output=None):
        batch, length, channels = x.shape
        x = x.reshape(-1, channels)
        q, scale = quantize(x, self.smooth)
        weights = self.weight.reshape(self.out_features, -1, 64).permute(1, 2, 0)
        parts = torch.bmm(
            q.permute(1, 0, 2).contiguous().float(), weights.contiguous().float()
        ).bfloat16()

        # Each group rounds to BF16 before it contributes to the next sum.
        acc = torch.zeros_like(parts[0])
        for i in range(channels // 64):
            factor = (scale[:, i, None] * self.scale[None, :, i]).bfloat16()
            acc = torch.addcmul(
                acc.float(), parts[i].float(), factor.float()
            ).bfloat16()
        if self.bias is not None:
            acc = (acc + self.bias).bfloat16()
        low = (x.float() @ self.down.float().T).bfloat16().float() @ self.up.float().T
        y = (acc.float() + low).to(x.dtype)
        if output is not None:
            y = output.copy_(y)
        return y.reshape(batch, length, self.out_features)


@torch.no_grad()
def replace_linears(unet):
    from nunchaku.models.linear import SVDQW4A4Linear

    layers = [
        (name, layer)
        for name, layer in unet.named_modules()
        if isinstance(layer, SVDQW4A4Linear)
    ]
    if len(layers) != 420:
        raise ValueError(f"Expected 420 SDXL INT4 layers, found {len(layers)}")
    for name, layer in layers:
        unet.set_submodule(name, Int4Linear(layer))
