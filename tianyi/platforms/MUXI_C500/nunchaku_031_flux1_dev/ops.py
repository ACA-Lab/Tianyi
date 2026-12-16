"""SVDQuant projections for the packed FLUX.1-dev INT4 checkpoint."""

import torch
from nunchaku.lora.flux.packer import NunchakuWeightPacker

from tianyi.platforms.MUXI_C500.nunchaku_qwen_image.ops import (
    GROUP_SIZE,
    unpack_awq_weight,
    unpack_svdq_scale,
    unpack_svdq_weight,
)

PACKER = NunchakuWeightPacker(bits=4, warp_n=128)


def reciprocal_offsets(positive, negative):
    offsets = torch.zeros(128, dtype=torch.int32)
    offsets[positive] = 1
    offsets[negative] = -1
    return offsets


# PTX approximate reciprocal differs from rounded FP32 division by one ULP
# for these BF16 fraction bits. The divisor is 7 for INT4 and 15 for UINT4.
OFFSETS = {
    7: reciprocal_offsets(
        [0, 10, 34, 42, 55, 65, 72, 77],
        [8, 24, 53, 99, 101, 103, 109, 115, 120, 125],
    ),
    15: reciprocal_offsets([8, 9, 47, 53, 55, 114], [5, 36, 79, 119]),
}


def inverse_scale(maximum, limit):
    values = maximum.contiguous().cpu()
    fraction = (values.view(torch.int32) >> 16) & 127
    step = values * (1.0 / limit)
    bits = (1.0 / step.double()).float().view(torch.int32)
    return (
        (bits + OFFSETS[limit][fraction.long()]).view(torch.float32).to(maximum.device)
    )


def bf16_round(x):
    return x.bfloat16().float()


class Modulation:
    def __init__(self, state, name, device):
        self.bias = state[name + ".bias"].to(device)
        scales = state[name + ".wscales"].T.float()
        zeros = state[name + ".wzeros"].T.float()
        width, groups = scales.shape
        weight = unpack_awq_weight(state[name + ".qweight"], width, groups * GROUP_SIZE)
        weight = weight.reshape(width, groups, GROUP_SIZE).float()
        weight = weight * scales.unsqueeze(-1) + zeros.unsqueeze(-1)
        self.weight = bf16_round(weight).flatten(1).to(device)

    def __call__(self, embedding):
        return (embedding.float() @ self.weight.T).bfloat16() + self.bias


class Projection:
    def __init__(self, state, name, device):
        def read(key):
            return state[f"{name}.{key}"]

        def vector(key):
            packed = read(key)
            return (
                unpack_svdq_scale(packed, packed.numel(), PACKER).flatten().to(device)
            )

        weight = unpack_svdq_weight(read("qweight"), PACKER)
        width = weight.shape[0]
        weight = weight.view(width, -1, GROUP_SIZE).permute(1, 2, 0)
        self.weight = weight.contiguous().to(torch.int8).to(device)
        scales = unpack_svdq_scale(read("wscales"), width, PACKER)
        self.scales = scales.T.contiguous().float().to(device)
        self.bias = vector("bias").float()
        self.smooth = vector("smooth")
        down = PACKER.unpack_lowrank_weight(read("lora_down"), True)
        up = PACKER.unpack_lowrank_weight(read("lora_up"), False)
        self.down = down.float().T.contiguous().to(device)
        self.up = up.float().T.contiguous().to(device)

    def multiply(self, x, codes, scales):
        dot = torch.bmm(codes.transpose(0, 1).float().contiguous(), self.weight.float())
        scales = bf16_round(scales).transpose(0, 1) * self.scales[:, None, :]
        terms = dot * bf16_round(scales)
        # The native kernel rounds after every group of 64 input channels.
        output = torch.zeros_like(terms[0])
        for term in terms:
            output = bf16_round(output + term)
        residual = bf16_round(x.float() @ self.down) @ self.up
        return bf16_round(bf16_round(output + self.bias) + residual)

    def __call__(self, x, unsigned=False):
        if unsigned:
            # The second MLP projection shifts GELU into the unsigned range.
            values = bf16_round(bf16_round(x + 0.171875) / self.smooth.float())
            lower, limit = 0, 15
        else:
            values = (x / self.smooth).float()
            lower, limit = -7, 7
        values = values.reshape(len(x), -1, GROUP_SIZE)
        maximum = (values if unsigned else values.abs()).amax(-1, keepdim=True)
        codes = (values * inverse_scale(maximum, limit)).round().clamp(lower, limit)
        scales = maximum * (1.0 / limit)
        # Bound the temporary group products for the 12,288-channel MLP.
        return torch.cat(
            [
                self.multiply(rows, quantized, scale)
                for rows, quantized, scale in zip(
                    x.split(512), codes.split(512), scales.split(512)
                )
            ]
        )
