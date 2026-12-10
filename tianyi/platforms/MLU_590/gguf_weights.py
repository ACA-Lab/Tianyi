"""Materialize Diffusers GGUF linear weights for accelerator offload."""

import torch
from accelerate import init_empty_weights
from diffusers.quantizers.gguf.utils import GGUFLinear, dequantize_gguf_tensor


def materialize_linears(transformer):
    # Use the same dequantization and cast as GGUFLinear.forward_native.
    for name, layer in list(transformer.named_modules()):
        if isinstance(layer, GGUFLinear):
            with init_empty_weights():
                dense = torch.nn.Linear(
                    layer.in_features, layer.out_features, bias=layer.bias is not None
                )
            weight = dequantize_gguf_tensor(layer.weight).to(layer.compute_dtype)
            dense.weight = torch.nn.Parameter(weight.detach(), requires_grad=False)
            if layer.bias is not None:
                bias = layer.bias.detach().to(layer.compute_dtype)
                dense.bias = torch.nn.Parameter(bias, requires_grad=False)
            parent, _, child = name.rpartition(".")
            setattr(transformer.get_submodule(parent), child, dense)
    transformer.hf_quantizer = None
