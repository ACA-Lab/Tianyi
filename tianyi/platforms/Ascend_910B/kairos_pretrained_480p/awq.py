"""Expand the Qwen2.5-VL AWQ checkpoint for Kairos on Ascend."""

import re
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file
from torch import nn
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration


class AWQLinear(nn.Linear):
    def _apply(self, fn, recurse=True):
        # Kairos casts the full encoder to BF16. Keep the unpacked GEMM weights in FP16.
        for name, param in self.named_parameters():
            target = fn(param.new_empty(0)).device
            setattr(self, name, nn.Parameter(param.to(target), requires_grad=False))
        return self

    def forward(self, x):
        output = nn.functional.linear(x.half(), self.weight)
        if self.bias is not None:
            output = output + self.bias.half()
        return output.to(x.dtype)


def unpack(x):
    # AWQ GEMM interleaves the low and high halves of each 32-bit word.
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
    return ((x[..., None] >> shifts) & 15).flatten(-2)


def dequantize(state, prefix, group_size):
    zeros = unpack(state.pop(prefix + ".qzeros"))
    scales = state.pop(prefix + ".scales").half()
    weight = unpack(state.pop(prefix + ".qweight")).view(zeros.shape[0], group_size, -1)
    values = (weight - zeros[:, None, :]).half() * scales[:, None, :]
    return values.flatten(0, 1).T.contiguous()


def load_awq(path, dtype):
    config = Qwen2_5_VLConfig.from_pretrained(path)
    quant = config.quantization_config
    if (
        quant["bits"] != 4
        or quant["version"].lower() != "gemm"
        or not quant["zero_point"]
    ):
        raise ValueError("Kairos requires 4-bit AWQ GEMM weights with zero points")
    del config.quantization_config
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Qwen2_5_VLForConditionalGeneration(config)
    model.lm_head = nn.Identity()
    mapping = getattr(model, "_checkpoint_conversion_mapping", {})
    state = {}
    for shard in Path(path).glob("*.safetensors"):
        for name, value in load_file(str(shard)).items():
            if name == "lm_head.weight":
                continue
            for pattern, replacement in mapping.items():
                name = re.sub(pattern, replacement, name)
            if value.is_floating_point():
                # Transformers 4.51 staged these tensors through FP16 before the BF16 cast.
                if not mapping:
                    value = value.half()
                value = value.to(dtype)
            state[name] = value

    for name in list(state):
        if not name.endswith(".qweight"):
            continue
        prefix = name.removesuffix(".qweight")
        layer = model.get_submodule(prefix)
        model.set_submodule(
            prefix,
            AWQLinear(
                layer.in_features,
                layer.out_features,
                bias=layer.bias is not None,
                device="meta",
            ),
        )
        state[prefix + ".weight"] = dequantize(state, prefix, quant["group_size"])
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()
