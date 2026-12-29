"""Reuse decoded GGUF linear weights while the source stays on the NPU."""

from contextlib import contextmanager
from unittest.mock import patch
from weakref import WeakKeyDictionary, ref

import torch


def weight_key(layer, weight, dtype):
    kind = getattr(weight, "tensor_type", None)
    if (
        weight is not layer.weight
        or weight.device.type != "npu"
        or getattr(kind, "name", None) not in ("Q8_0", "BF16")
        or weight.is_inference()
        or weight.requires_grad
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or getattr(weight, "patches", None)
        or layer.training
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    # GGMLTensor exposes the decoded shape, which differs from the packed size.
    return (
        weight.data_ptr(),
        weight._version,
        weight.dtype,
        weight.device,
        weight.size(),
        weight.shape,
        weight.stride(),
        weight.storage_offset(),
        kind,
        dtype,
        layer.dequant_dtype,
        layer.patch_dtype,
    )


@contextmanager
def resident_weights():
    from gguf_nodes.ops import GGMLOps

    linear = GGMLOps.Linear
    decode = linear.get_weight
    apply = linear._apply
    cache = WeakKeyDictionary()

    def move(layer, *args, **kwargs):
        cache.pop(layer, None)
        return apply(layer, *args, **kwargs)

    def read(layer, tensor, dtype):
        if tensor is None or tensor is layer.bias:
            return decode(layer, tensor, dtype)
        key = weight_key(layer, tensor, dtype)
        if key is None:
            cache.pop(layer, None)
            return decode(layer, tensor, dtype)
        if layer in cache:
            source, previous, value, version = cache[layer]
            if source() is tensor and key == previous and value._version == version:
                return value
        value = decode(layer, tensor, dtype)
        cache[layer] = ref(tensor), key, value, value._version
        return value

    with patch.object(linear, "get_weight", read), patch.object(linear, "_apply", move):
        yield
