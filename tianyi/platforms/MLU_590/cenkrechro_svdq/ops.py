"""CenKreChro's rank-32 SVDQuant projections on MLU590."""

import torch

from tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.mlu_weight_layout import (
    unpack_awq_int4,
    unpack_int4_weight,
    unpack_lowrank,
    unpack_scale,
)


@torch.no_grad()
def prepare_weights(model):
    from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear

    for layer in model.modules():
        if isinstance(layer, AWQW4A16Linear):
            layer.register_buffer(
                "codes",
                unpack_awq_int4(layer.qweight, layer.out_features, layer.in_features),
            )
        elif isinstance(layer, SVDQW4A4Linear):
            n, k = layer.out_features, layer.in_features
            groups = k // 64
            codes = unpack_int4_weight(layer.qweight).reshape(n, groups, 64)
            layer.register_buffer("codes", codes.permute(1, 2, 0).contiguous())
            layer.register_buffer("scales", unpack_scale(layer.wscales, n, groups))
            layer.register_buffer(
                "smooth", unpack_scale(layer.smooth_factor, k, 1).flatten()
            )
            layer.register_buffer(
                "down", unpack_lowrank(layer.proj_down, down=True).float()
            )
            layer.register_buffer(
                "up", unpack_lowrank(layer.proj_up, down=False).float()
            )
            bias = (
                unpack_scale(layer.bias, n, 1).flatten()
                if layer.bias is not None
                else None
            )
            layer.register_buffer("output_bias", bias)


def awq_linear(layer, x):
    n, k = layer.out_features, layer.in_features
    codes = layer.codes.float().reshape(n, k // 64, 64)
    scales = layer.wscales.T.unsqueeze(-1).expand_as(codes)
    zeros = layer.wzeros.T.unsqueeze(-1).expand_as(codes)
    weights = torch.addcmul(zeros, codes, scales).bfloat16().reshape(n, k)
    rows = [(weights * row).float().sum(-1).bfloat16() for row in x.reshape(-1, k)]
    result = torch.stack(rows).reshape(*x.shape[:-1], n)
    return result + layer.bias if layer.bias is not None else result


def quantize(x, smooth, unsigned):
    # Only the quantized branch of the second MLP projection uses shifted GELU.
    if unsigned:
        x = (x + 0.171875).bfloat16()
    groups = (x.float() / smooth.float()).bfloat16().reshape(len(x), -1, 64)
    limit = 15 if unsigned else 7
    scale = groups.abs().amax(-1).float() * (1.0 / limit)
    codes = torch.round(groups.float() * scale.reciprocal().unsqueeze(-1))
    codes = torch.nan_to_num(codes, nan=0.0).clamp(0 if unsigned else -8, limit)
    return codes.permute(1, 0, 2).contiguous(), scale.bfloat16().T.contiguous()


def svdq_linear(layer, x, *, unsigned=False):
    flat = x.reshape(-1, x.shape[-1])
    codes, scales = quantize(flat, layer.smooth, unsigned)
    acc = flat.new_zeros((len(flat), layer.out_features))
    # FP32 holds the exact 64-term integer dots. Round each group sum to BF16.
    for start in range(0, len(codes), 8):
        block = slice(start, start + 8)
        dots = torch.bmm(codes[block].float(), layer.codes[block].float())
        for index, dot in enumerate(dots, start):
            factor = scales[index, :, None] * layer.scales[:, index]
            acc = torch.addcmul(acc, dot.bfloat16(), factor)
    if layer.output_bias is not None:
        acc = acc + layer.output_bias
    low = torch.mm(flat.float(), layer.down.T).bfloat16()
    result = torch.addmm(acc.float(), low.float(), layer.up.T).bfloat16()
    return result.reshape(*x.shape[:-1], layer.out_features)


def fused_gelu_mlp(x, fc1, fc2, pad_size=256):
    value = svdq_linear(fc1, x).float()
    cube = value * value * value
    gelu = value * (0.5 + 0.5 * torch.tanh(0.79788456 * (value + 0.044715 * cube)))
    return svdq_linear(fc2, gelu.bfloat16(), unsigned=True)


def unpack_rotary(packed):
    batch, tokens, dim = packed.shape
    return (
        packed.reshape(batch, tokens // 16, dim // 8, 8, 4, 2, 2)
        .permute(0, 1, 2, 5, 3, 4, 6)
        .reshape(batch, tokens // 16, dim // 8, 16, 8)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch, tokens, dim // 2, 2)
    )


def norm_rope(x, norm, rotary):
    hidden = x.unflatten(-1, (-1, 128)).float()
    inv = torch.rsqrt(hidden.square().sum(-1, keepdim=True) / 128 + norm.eps)
    hidden = hidden * (inv * norm.weight.float())
    sin, cos = rotary[:, : x.shape[1], None].unbind(-1)
    a, b = hidden.unflatten(-1, (64, 2)).unbind(-1)
    # The FLUX kernel rounds once, after both RMS normalization and rotation.
    return (
        torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
        .reshape_as(x)
        .to(x.dtype)
    )


def project_qkv(x, projection, norm_q, norm_k, packed):
    q, k, v = svdq_linear(projection, x).chunk(3, dim=-1)
    rotary = unpack_rotary(packed)
    return torch.cat(
        (norm_rope(q, norm_q, rotary), norm_rope(k, norm_k, rotary), v), dim=-1
    )
