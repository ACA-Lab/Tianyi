"""GemLite's packed linear interface for the Bonsai loader on MACA."""

import json
from pathlib import Path

import torch

GEMLITE_TRITON_CONFIG_CACHE = {}


class DType:
    FP16 = torch.float16


def set_packing_bitwidth(bits):
    if bits != 8:
        raise ValueError("Bonsai uses byte-packed weights")


class GemLiteLinearTriton(torch.nn.Module):
    """Run the publisher's packed layers with MACA matrix products."""

    def __init__(
        self, W_nbits, group_size, in_features, out_features, input_dtype, output_dtype
    ):
        super().__init__()
        self.bits = W_nbits
        self.group_size = group_size
        self.in_features = in_features
        self.out_features = out_features
        self.input_dtype = input_dtype
        self.output_dtype = output_dtype

    @staticmethod
    def load_config(filename):
        GEMLITE_TRITON_CONFIG_CACHE.update(json.loads(Path(filename).read_text()))

    def load_state_dict(self, state_dict):
        # The loader moves these tensors itself. A module-wide half() would
        # also cast the transformer's FP32 scales and offsets.
        self.W_q = state_dict["W_q"]
        self.scales = state_dict["scales"]
        self.zeros = state_dict["zeros"]
        self.bias = state_dict.get("bias")
        self.group_mode = state_dict["metadata"][10].item()

    def group_weight(self, group):
        count = 8 // self.bits
        length = self.group_size // count
        packed = self.W_q[group * length : (group + 1) * length].int()
        shifts = (
            torch.arange(count, device=packed.device, dtype=torch.int32) * self.bits
        )
        codes = (packed[:, None, :] >> shifts[None, :, None]) & ((1 << self.bits) - 1)
        codes = codes.reshape(self.group_size, self.out_features).to(self.scales.dtype)
        scale, zero = self.scales[group], self.zeros[group]
        if self.group_mode == 3:
            return ((codes - zero) * scale).to(self.input_dtype)
        return torch.addcmul(zero, codes, scale).to(self.input_dtype)

    def forward(self, x):
        flat = x.reshape(-1, self.in_features)
        result = torch.zeros(
            (len(flat), self.out_features), device=x.device, dtype=torch.float32
        )
        for group, activation in enumerate(flat.split(self.group_size, dim=1)):
            weight = self.group_weight(group)
            result.add_(torch.mm(activation, weight, out_dtype=torch.float32))
        result = result.to(self.output_dtype)
        if self.bias is not None:
            result += self.bias
        return result.reshape(*x.shape[:-1], self.out_features)
