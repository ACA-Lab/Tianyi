"""Keep verified Q6_K linear weights in CPU memory between denoising steps."""

from contextlib import contextmanager
from unittest.mock import patch
from weakref import WeakKeyDictionary, ref

import torch


def weight_key(layer, tensor, dtype):
    from gguf import GGMLQuantizationType

    if (
        tensor is not layer.weight
        or tensor.device.type != "npu"
        or tensor.ndim != 2
        or getattr(tensor, "tensor_type", None) != GGMLQuantizationType.Q6_K
        or dtype not in (torch.float16, torch.bfloat16)
        or layer.training
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or tensor.is_inference()
        or tensor.requires_grad
        or getattr(tensor, "patches", None)
        or getattr(layer.bias, "patches", None)
        or getattr(layer, "weight_function", None)
        or getattr(layer, "bias_function", None)
    ):
        return None
    return (
        tensor._version,
        tensor.data_ptr(),
        tensor.device,
        tensor.dtype,
        tensor.shape,
        tensor.storage_offset(),
        tensor.stride(),
        tensor.tensor_type,
        dtype,
        layer.dequant_dtype,
        layer.patch_dtype,
    )


@contextmanager
def host_weights():
    from gguf_nodes.ops import GGMLOps

    linear = GGMLOps.Linear
    decode = linear.get_weight
    cache = WeakKeyDictionary()
    remaining = 32 * 2**30

    def read(layer, tensor, dtype):
        nonlocal remaining
        if tensor is None or tensor is layer.bias:
            return decode(layer, tensor, dtype)
        key = weight_key(layer, tensor, dtype)
        if layer in cache:
            source, previous, host = cache[layer]
            if source() is tensor and key == previous:
                return host.to(tensor.device, copy=True)
            del cache[layer]
            remaining += host.nbytes

        weight = decode(layer, tensor, dtype)
        if (
            key is None
            or weight.dtype != dtype
            or weight.device != tensor.device
            or weight.ndim != 2
            or weight.nbytes > remaining
        ):
            return weight

        # Verify the CPU round trip against a fresh decode before reusing a layer.
        host = weight.to("cpu", copy=True)
        repeat = decode(layer, tensor, dtype)
        restored = host.to(tensor.device, copy=True)
        if not torch.equal(
            repeat.cpu().contiguous().view(torch.uint8),
            restored.cpu().contiguous().view(torch.uint8),
        ):
            raise RuntimeError("Q6_K weight changed during CPU offload")
        if weight_key(layer, tensor, dtype) == key:
            cache[layer] = ref(tensor), key, host
            remaining -= host.nbytes
        return weight

    with patch.object(linear, "get_weight", read):
        yield
