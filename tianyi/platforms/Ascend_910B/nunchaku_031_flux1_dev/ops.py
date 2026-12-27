"""BF16 projections for the Nunchaku 0.3.1 INT4 checkpoint."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from nunchaku.lora.flux.packer import NunchakuWeightPacker

from tianyi.models.nunchaku_031_flux1_dev.blocks import OFFSETS, bf16_round
from tianyi.platforms.Ascend_910B.nunchaku_packing import (
    unpack_awq_weight,
    unpack_scale,
    unpack_weight,
)

PACKER = NunchakuWeightPacker(bits=4, warp_n=128)


@lru_cache
def reciprocal_table(device, limit):
    # Every group maximum is a nonnegative BF16 value. Use its bits as the index.
    indices = torch.arange(32768, dtype=torch.int32)
    maxima = (indices << 16).view(torch.float32)
    steps = maxima * (1.0 / limit)
    bits = (1.0 / steps.double()).float().view(torch.int32)
    table = (bits + OFFSETS[limit][(indices & 127).long()]).view(torch.float32)
    table[0] = 0
    return table.to(device)


class Modulation:
    def __init__(self, state, name, device):
        self.bias = state[name + ".bias"].to(device)
        self.weight = unpack_awq_weight(
            state[name + ".qweight"], state[name + ".wscales"], state[name + ".wzeros"]
        ).to(device)

    def __call__(self, embedding):
        return (embedding @ self.weight.T) + self.bias


class Projection:
    def __init__(self, state, name, device):
        def read(key):
            return state[f"{name}.{key}"]

        def vector(key):
            packed = read(key)
            return unpack_scale(packed, packed.numel(), PACKER).flatten().to(device)

        codes = unpack_weight(read("qweight"), PACKER)
        rows = codes.size(0)
        scales = unpack_scale(read("wscales"), rows, PACKER)
        self.load_weight(codes, scales, device)
        self.bias = vector("bias").float()
        self.smooth = vector("smooth")
        down = PACKER.unpack_lowrank_weight(read("lora_down"), True)
        up = PACKER.unpack_lowrank_weight(read("lora_up"), False)
        self.down = down.float().T.contiguous().to(device)
        self.up = up.float().T.contiguous().to(device)

    def load_weight(self, codes, scales, device):
        weight = codes.view(codes.size(0), -1, 64).float() * scales.float().unsqueeze(
            -1
        )
        self.weight = weight.bfloat16().flatten(1).to(device)

    def project(self, codes, scales):
        activations = (codes * scales).flatten(1).bfloat16()
        return F.linear(activations, self.weight).float()

    def __call__(self, x, unsigned=False):
        if unsigned:
            # Only the quantized path shifts the GELU output into the unsigned range.
            values = bf16_round(bf16_round(x + 0.171875) / self.smooth.float())
            lower, limit = 0, 15
        else:
            values = (x / self.smooth).float()
            lower, limit = -7, 7
        values = values.reshape(len(x), -1, 64)
        maximum = (values if unsigned else values.abs()).amax(-1, keepdim=True)
        indices = maximum.contiguous().view(torch.int32) // 65536
        table = reciprocal_table(x.device, limit)
        inverse = table.index_select(0, indices.flatten().long()).view_as(maximum)
        codes = (values * inverse).round().clamp(lower, limit)
        scales = bf16_round(maximum * (1.0 / limit))
        output = self.project(codes, scales)
        residual = bf16_round(x.float() @ self.down) @ self.up
        return bf16_round(bf16_round(output + self.bias) + residual)
