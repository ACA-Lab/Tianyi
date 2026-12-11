"""Decode the native Bonsai GemLite and HQQ payloads for MLU linear layers."""

import json
from enum import IntEnum

import torch
from torch import nn
from torch.nn import functional as F


class DType(IntEnum):
    FP16 = 1


def set_packing_bitwidth(bits):
    if bits != 8:
        raise ValueError(f"Expected GemLite byte packing, got {bits}")


def unpack_gemlite(state, bits):
    rows, columns = map(int, state["orig_shape"])
    packed, scale, offset = (state[key] for key in ("W_q", "scales", "zeros"))
    codes_per_byte = 8 // bits
    expected_meta = [0, bits, 128, (1 << bits) - 1, codes_per_byte, 1, 1, 0, 0, 0, 4, 1]
    if state["metadata"].tolist() != expected_meta:
        raise ValueError("Unexpected GemLite layer metadata")
    if (
        packed.dtype != torch.uint8
        or packed.shape != (columns // codes_per_byte, rows)
        or scale.shape != (columns // 128, rows)
        or offset.shape != scale.shape
        or scale.dtype != torch.float32
        or offset.dtype != torch.float32
    ):
        raise ValueError("Invalid packed GemLite tensors")

    shifts = torch.arange(0, 8, bits, dtype=torch.int32)[None, :, None]
    codes = (packed.to(torch.int32)[:, None, :] >> shifts) & ((1 << bits) - 1)
    groups = codes.reshape(columns // 128, 128, rows)
    if bits == 1:
        values = groups.float() * scale[:, None, :] + offset[:, None, :]
    else:
        # The bound keeps the affine sum exact in FP64 before its original FP32 rounding.
        nonzero = (scale != 0) & (offset != 0)
        exponent_gap = (torch.frexp(scale)[1] - torch.frexp(offset)[1]).abs()
        if (exponent_gap[nonzero] > 24).any():
            raise ValueError(
                "GemLite affine scales exceed the supported exponent range"
            )
        table = (
            scale[:, None, :].double()
            * torch.arange(4, dtype=torch.float64)[None, :, None]
            + offset[:, None, :].double()
        ).float()
        values = table.gather(1, groups.long())
    return values.half().reshape(columns, rows).T.contiguous()


def unpack_hqq(state):
    expected = {
        "nbits": 4,
        "group_size": 64,
        "axis": 1,
        "packing": "4bit_u8",
        "view_as_float": False,
        "quant_scale": False,
        "quant_zero": False,
    }
    if any(state[key] != value for key, value in expected.items()):
        raise ValueError("Unexpected Bonsai HQQ layer metadata")
    packed, scale, zero = (state[key] for key in ("W_q", "scale", "zero"))
    rows, columns = map(int, state["shape"])
    if packed.dtype != torch.uint8 or packed.numel() * 2 != rows * columns:
        raise ValueError("Invalid HQQ packed weight shape")
    codes = torch.cat((packed >> 4, packed & 15), dim=0).reshape(-1, 64)
    offset = (-zero.float() * scale.float()).half()
    return (
        (codes.float() * scale.float() + offset.float()).half().reshape(rows, columns)
    )


def linear(value, weight, bias):
    flattened = value.reshape(-1, value.shape[-1]).contiguous()
    # CNNL selects MatMulEx with FP32 accumulation for the affine form.
    zeros = weight.new_zeros(weight.shape[0])
    result = F.linear(flattened, weight, zeros).reshape(
        *value.shape[:-1], weight.shape[0]
    )
    return result if bias is None else result + bias


class GemLiteLinearTriton(nn.Module):
    def __init__(
        self, W_nbits, group_size, in_features, out_features, input_dtype, output_dtype
    ):
        super().__init__()
        if (
            W_nbits not in (1, 2)
            or group_size != 128
            or input_dtype != output_dtype
            or input_dtype != DType.FP16
        ):
            raise ValueError("Unsupported Bonsai GemLite layer type")
        self.bits = W_nbits
        self.in_features = in_features
        self.out_features = out_features
        self.weight = None
        self.register_buffer("decoded", None, persistent=False)

    @staticmethod
    def load_config(path):
        with open(path) as file:
            json.load(file)

    def load_state_dict(self, state, **kwargs):
        if tuple(state["orig_shape"].tolist()) != (self.out_features, self.in_features):
            raise ValueError(
                "Packed GemLite weights do not match the linear dimensions"
            )
        self.decoded = unpack_gemlite(state, self.bits)
        self.W_q = state["W_q"]
        self.scales = state["scales"]
        self.zeros = state["zeros"]
        self.bias = state.get("bias")

    def forward(self, value):
        return linear(value, self.decoded, self.bias)


class HQQLinear(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.register_buffer("decoded", unpack_hqq(state), persistent=False)
        self.register_buffer("bias", state.get("bias"), persistent=False)
        self.out_features, self.in_features = self.decoded.shape
        self.weight = None

    def forward(self, value):
        return linear(value, self.decoded, self.bias)


def load_text_encoder(path, *, device):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    state = torch.load(
        path / "qmodel.pt", map_location="cpu", weights_only=False, mmap=True
    )
    for name, tensors in state.items():
        if "W_q" in tensors:
            parent, _, leaf = name.rpartition(".")
            setattr(model.get_submodule(parent), leaf, HQQLinear(tensors))
        else:
            module = model.get_submodule(name)
            for key, value in tensors.items():
                if getattr(module, key).shape != value.shape:
                    raise ValueError(f"Unexpected weight shape for {name}.{key}")
                setattr(module, key, nn.Parameter(value.half(), requires_grad=False))
    # Native HQQ preparation casts the config-derived buffers in unchanged leaf modules.
    for name, module in model.named_modules():
        if name not in state and not list(module.children()):
            module.to(dtype=torch.float16)
    return model.to(device).eval().requires_grad_(False)
