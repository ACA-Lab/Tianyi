"""Match the four A100 shards with one full sequence on MLU590."""

import torch
import torch.nn.functional as F


def attention(q, k, v):
    # Wan-Alpha attends to the padded sequence as one Ulysses group.
    q, k, v = (x.bfloat16().transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()


def linear_fp32(layer, x):
    # The time layers and output head use FP32 math on BF16 parameters.
    weight = layer.weight.bfloat16().float()
    bias = layer.bias.bfloat16().float()
    return F.linear(x.float(), weight, bias)


def _cast_weights(module, inputs):
    saved = {}
    for name, param in module.named_parameters(recurse=False):
        if param.dtype == torch.float32:
            saved[name] = param.data
            param.data = param.data.bfloat16()
    module._fp32_weights = saved


def _restore_weights(module, inputs, output):
    for name, value in module._fp32_weights.items():
        getattr(module, name).data = value
    del module._fp32_weights


def use_bf16_weights(model):
    # Keep the FP32 master weights. FSDP casts only the current module for forward.
    for module in model.modules():
        if any(p.dtype == torch.float32 for p in module.parameters(recurse=False)):
            module.register_forward_pre_hook(_cast_weights)
            module.register_forward_hook(_restore_weights, always_call=True)
