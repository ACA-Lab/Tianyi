"""Run Nunchaku's 64-channel INT4 groups on Ascend."""

from types import MethodType

import torch
import torch_npu
from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear


def _unpack_weight(packed, packer):
    # Each MMA word stores eight signed nibbles in lane order.
    rows, half_width = packed.shape
    width = half_width * 2
    words = packed.contiguous().view(torch.int32).long()
    values = (words.unsqueeze(-1) >> torch.arange(0, 32, 4)) & 15
    values = torch.where(values >= 8, values - 16, values).to(torch.int8)
    tiles = values.reshape(
        rows // packer.mem_n,
        width // packer.mem_k,
        packer.num_k_packs,
        packer.num_n_packs,
        packer.num_n_lanes,
        packer.num_k_lanes,
        packer.n_pack_size,
        packer.k_pack_size,
        packer.reg_n,
        packer.reg_k,
    )
    return tiles.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).reshape(rows, width)


def _unpack_scale(packed, rows, packer):
    size = min(max(packer.warp_n // packer.num_lanes, 2), 8)
    lanes = min(packer.num_lanes, packer.warp_n // size)
    packs = packer.warp_n // (size * lanes)
    tiles = packed.reshape(
        rows // packer.warp_n, -1, packs, lanes // 4, 4, size // 2, 2
    )
    return tiles.permute(0, 2, 3, 5, 4, 6, 1).reshape(rows, -1)


def _awq_weight(layer):
    rows, width = layer.out_features, layer.in_features
    words = layer.qweight.long().reshape(rows // 4, width // 64, 4, 2, 4)
    values = (words.unsqueeze(-1) >> torch.arange(0, 32, 4)) & 15
    tiles = values.reshape(rows // 4, width // 64, 4, 2, 4, 2, 4)
    groups = tiles.permute(0, 2, 1, 3, 6, 4, 5).reshape(rows, width // 64, 64)
    weight = torch.addcmul(
        layer.wzeros.T.float().unsqueeze(-1),
        groups.float(),
        layer.wscales.T.float().unsqueeze(-1),
    )
    return weight.bfloat16().reshape(rows, width)


def _awq_forward(layer, x):
    # Round the products to BF16 before reducing in FP32.
    rows = [
        (layer.dequantized * row).bfloat16().float().sum(-1).bfloat16()
        for row in x.reshape(-1, layer.in_features)
    ]
    result = torch.stack(rows).reshape(*x.shape[:-1], layer.out_features)
    return result if layer.bias is None else result + layer.bias


def _quantize(x, smooth, unsigned):
    if unsigned:
        # Nunchaku shifts only the quantized branch after GELU.
        x = (x + 0.171875).bfloat16()
    groups = (x.float() / smooth.float()).bfloat16().reshape(x.shape[0], -1, 64)
    lower, upper = (0, 15) if unsigned else (-8, 7)
    scale = groups.abs().amax(-1).float() * (1.0 / upper)
    values = torch.round(groups.float() * scale.reciprocal().unsqueeze(-1))
    values = torch.nan_to_num(values, nan=0.0).clamp(lower, upper)
    return values.permute(1, 0, 2).contiguous().to(
        torch.int8
    ), scale.bfloat16().T.contiguous()


def _project(layer, x):
    flat = x.reshape(-1, x.shape[-1])
    activations, scales = _quantize(flat, layer.smooth, layer.act_unsigned)
    output = x.new_zeros((flat.shape[0], layer.out_features))
    for index in range(len(activations)):
        dot = torch_npu.npu_quant_matmul(
            activations[index],
            layer.groups[index].T,
            layer.unit_scale,
            output_dtype=torch.int32,
        )
        factor = scales[index, :, None] * layer.scales[None, :, index]
        output = torch.addcmul(output, dot.bfloat16(), factor)
    if layer.offset is not None:
        output = output + layer.offset
    low = torch.mm(flat.float(), layer.down.T).bfloat16()
    result = torch.addmm(output.float(), low.float(), layer.up.T).bfloat16()
    return result.reshape(*x.shape[:-1], layer.out_features)


def _svdq_forward(layer, x, output=None):
    result = _project(layer, x)
    if output is None:
        return result
    output.copy_(result.reshape_as(output))
    return output


def gelu_mlp(x, fc1, fc2):
    # Match the fused kernel's FP32 tanh polynomial before the second projection.
    y = _project(fc1, x).float()
    cube = y * y * y
    y = y * (0.5 + 0.5 * torch.tanh(0.79788456 * (y + 0.044715 * cube)))
    return _project(fc2, y.bfloat16())


@torch.no_grad()
def prepare_transformer(transformer):
    packer = NunchakuWeightPacker(bits=4)
    for layer in transformer.modules():
        if isinstance(layer, AWQW4A16Linear):
            layer.register_buffer("dequantized", _awq_weight(layer), persistent=False)
            layer.forward = MethodType(_awq_forward, layer)
        elif isinstance(layer, SVDQW4A4Linear):
            rows, width = layer.out_features, layer.in_features
            weights = _unpack_weight(layer.qweight, packer)
            bias = (
                None
                if layer.bias is None
                else _unpack_scale(layer.bias, rows, packer).flatten()
            )
            buffers = {
                "groups": weights.reshape(rows, width // 64, 64)
                .transpose(0, 1)
                .contiguous(),
                "unit_scale": torch.ones(1),
                "scales": _unpack_scale(layer.wscales, rows, packer).T.contiguous().T,
                "offset": bias,
                "smooth": _unpack_scale(layer.smooth_factor, width, packer).flatten(),
                "down": packer.unpack_lowrank_weight(
                    layer.proj_down, down=True
                ).float(),
                "up": packer.unpack_lowrank_weight(layer.proj_up, down=False).float(),
            }
            for name, value in buffers.items():
                layer.register_buffer(name, value, persistent=False)
            layer.forward = MethodType(_svdq_forward, layer)
