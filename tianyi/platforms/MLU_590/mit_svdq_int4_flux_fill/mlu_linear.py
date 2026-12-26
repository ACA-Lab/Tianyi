"""Nunchaku W4A4 and AWQ linear layers on MLU."""

import torch

from .mlu_awq import awq_gemv
from .mlu_w4a4 import grouped_int4_gemm, lowrank_and_bias, quantize_activation
from .mlu_weight_layout import (
    unpack_awq_int4,
    unpack_int4_weight,
    unpack_lowrank,
    unpack_scale,
)


class W4A4Linear(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        n, half_k = state["qweight"].shape
        self.in_features = half_k * 2
        self.out_features = n
        k = self.in_features
        self.register_buffer(
            "qweight",
            unpack_int4_weight(state["qweight"].to("mlu")).reshape(n, k // 64, 64),
        )
        self.register_buffer(
            "wscales", unpack_scale(state["wscales"].to("mlu"), n, k // 64)
        )
        self.register_buffer(
            "smooth", unpack_scale(state["smooth"].to("mlu"), k, 1).reshape(k)
        )
        self.register_buffer(
            "bias", unpack_scale(state["bias"].to("mlu"), n, 1).reshape(n)
        )
        self.register_buffer("down", unpack_lowrank(state["lora_down"].to("mlu"), True))
        self.register_buffer("up", unpack_lowrank(state["lora_up"].to("mlu"), False))

    def forward(self, x, quant_input=None, unsigned=False):
        assert x.device.type == "mlu"
        flat = x.reshape(-1, self.in_features)
        qx = flat if quant_input is None else quant_input.reshape_as(flat)
        qa, sa = quantize_activation(qx, self.smooth, unsigned)
        main = grouped_int4_gemm(qa, sa, self.qweight, self.wscales)
        out = lowrank_and_bias(flat, self.down, self.up, main, self.bias)
        return out.reshape(*x.shape[:-1], self.out_features)


class AWQLinear(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.out_features = state["bias"].numel()
        self.in_features = state["qweight"].numel() * 8 // self.out_features
        self.register_buffer(
            "qweight",
            unpack_awq_int4(
                state["qweight"].to("mlu"), self.out_features, self.in_features
            ),
        )
        for name in ["wscales", "wzeros", "bias"]:
            self.register_buffer(name, state[name].to("mlu"))

    def forward(self, x):
        return awq_gemv(x, self.qweight, self.wscales, self.wzeros, self.bias)
