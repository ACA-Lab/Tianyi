"""Expand SkyReels Q3_K matrices on CPU and reuse them across Euler steps."""

from contextlib import contextmanager
from unittest.mock import patch
from weakref import WeakKeyDictionary, ref

import torch


@contextmanager
def host_weights():
    from gguf import GGMLQuantizationType
    from gguf_nodes.dequant import is_quantized
    from gguf_nodes.ops import GGMLOps

    linear = GGMLOps.Linear
    decode = linear.get_weight
    cache = WeakKeyDictionary()

    def read(layer, tensor, dtype):
        if tensor is None or not is_quantized(tensor):
            return decode(layer, tensor, dtype)
        weight = layer.weight
        if (
            tensor.tensor_type != GGMLQuantizationType.Q3_K
            or layer.training
            or weight.requires_grad
            or weight.is_inference()
            or torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or weight.patches
            or tensor.patches
            or layer.dequant_dtype is not None
            or layer.patch_dtype is not None
        ):
            raise ValueError("Expected frozen, unpatched SkyReels Q3_K weights")

        # A device transfer can return a new tensor for the same packed matrix.
        if tensor is not weight and not torch.equal(tensor.cpu(), weight.cpu()):
            raise RuntimeError("Packed Q3_K bytes changed during transfer")
        key = (
            weight._version,
            weight.data_ptr(),
            weight.shape,
            weight.stride(),
            weight.device,
            tensor.device,
            dtype,
        )
        if layer in cache:
            source, previous, host = cache[layer]
            if source() is weight and key == previous:
                return host.to(tensor.device, copy=True)

        packed = tensor.cpu()
        host = decode(layer, packed, dtype)
        if not torch.isfinite(host).all() or not torch.equal(
            host.view(torch.uint8), decode(layer, packed, dtype).view(torch.uint8)
        ):
            raise RuntimeError("Inconsistent Q3_K decoding on CPU")
        cache[layer] = ref(weight), key, host
        return host.to(tensor.device, copy=True)

    with patch.object(linear, "get_weight", read):
        yield
