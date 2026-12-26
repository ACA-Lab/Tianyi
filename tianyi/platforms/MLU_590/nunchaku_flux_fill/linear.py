"""Implement W4A4 and AWQ linear layers for the native Nunchaku checkpoint."""

import torch

from .layout import (
    dequantize_awq,
    grouped_int4_mm_original_accum,
    quantize_activation,
    require_mlu,
    unpack_awq_weight,
    unpack_int4_weight,
    unpack_lowrank,
    unpack_scale,
)


class MLUW4A4:
    def __init__(self, state, prefix):
        self.raw = {
            k.removeprefix(prefix + "."): v
            for k, v in state.items()
            if k.startswith(prefix + ".")
        }
        assert set(self.raw) == {
            "qweight",
            "wscales",
            "bias",
            "smooth",
            "smooth_orig",
            "lora_down",
            "lora_up",
        }, (prefix, self.raw.keys())
        for v in self.raw.values():
            require_mlu(v)
        q = self.raw["qweight"]
        self.n = q.shape[0]
        self.k = q.shape[1] * 2
        self.dtype = self.raw["bias"].dtype
        self.qweight = unpack_int4_weight(q)
        self.wscale = unpack_scale(self.raw["wscales"], self.n, self.k // 64)
        self.bias = unpack_scale(self.raw["bias"], self.n).reshape(self.n)
        self.smooth = unpack_scale(self.raw["smooth"], self.k).reshape(self.k)
        self.down = unpack_lowrank(self.raw["lora_down"], True)
        self.up = unpack_lowrank(self.raw["lora_up"], False)

    def __call__(self, x, *, gelu_input=False):
        require_mlu(x)
        assert x.dtype == self.dtype and x.shape[-1] == self.k
        shape = x.shape
        x = x.reshape(-1, self.k)
        q, scales = quantize_activation(
            x, self.smooth, unsigned=gelu_input, shift=0.171875 if gelu_input else 0.0
        )
        # Original low-rank down sees unshifted x, before quantization/smoothing.
        down = x.float() @ self.down.float().T
        out = grouped_int4_mm_original_accum(q, scales, self.qweight, self.wscale)
        # launch_bias precedes EpilogueLoraUp; both intermediate BF16 roundings retained.
        out = (out + self.bias).to(self.dtype)
        out = (out.float() + down.to(self.dtype).float() @ self.up.float().T).to(
            self.dtype
        )
        return out.reshape(*shape[:-1], self.n)


class MLUAWQ:
    def __init__(self, state, prefix):
        self.raw = {
            k.removeprefix(prefix + "."): v
            for k, v in state.items()
            if k.startswith(prefix + ".")
        }
        assert set(self.raw) == {"qweight", "wscales", "wzeros", "bias"}
        for v in self.raw.values():
            require_mlu(v)
        self.q = unpack_awq_weight(self.raw["qweight"])
        self.weight = dequantize_awq(self.q, self.raw["wscales"], self.raw["wzeros"])
        self.dtype = self.weight.dtype
        self.n, self.k = self.weight.shape

    def __call__(self, x):
        require_mlu(x)
        assert x.dtype == self.dtype and x.shape[-1] == self.k
        # Actual official CUDA GEMV multiplies each pair in input dtype, then sums F32.
        # At batch1, token/temb projection uses this path. Chunking limits scratch.
        shape = x.shape
        x = x.reshape(-1, self.k)
        parts = []
        for row in x:
            out = torch.empty(self.n, dtype=self.dtype, device=x.device)
            for start in range(0, self.n, 256):
                prod = (self.weight[start : start + 256] * row).to(self.dtype)
                out[start : start + 256] = prod.float().sum(-1).to(self.dtype)
            parts.append(out)
        y = torch.stack(parts)
        y = (y + self.raw["bias"]).to(self.dtype)
        return y.reshape(*shape[:-1], self.n)
