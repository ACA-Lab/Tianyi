"""Reuse Q3_K matrices decoded on the NPU across Wan sampling steps."""

from contextlib import contextmanager
from unittest.mock import patch
from weakref import WeakKeyDictionary

import torch


def snapshot(tensor):
    # GGMLTensor.shape describes the decoded matrix. Its storage holds packed bytes.
    return tensor.data.contiguous().cpu().view(torch.uint8).numpy().tobytes()


@contextmanager
def host_weights():
    from gguf import GGMLQuantizationType
    from gguf_nodes.ops import GGMLOps

    linear = GGMLOps.Linear
    decode = linear.get_weight
    cache = WeakKeyDictionary()

    def read(layer, tensor, dtype):
        if getattr(tensor, "tensor_type", None) != GGMLQuantizationType.Q3_K:
            return decode(layer, tensor, dtype)
        if (
            layer.training
            or torch.is_grad_enabled()
            or layer.weight.requires_grad
            or tensor.requires_grad
            or layer.weight.patches
            or tensor.patches
            or getattr(layer.bias, "patches", ())
            or getattr(layer, "weight_function", ())
            or getattr(layer, "bias_function", ())
            or tensor.device.type != "npu"
            or dtype != torch.float16
        ):
            cache.pop(layer, None)
            return decode(layer, tensor, dtype)

        # Inference tensors have no version counter. Compare the packed bytes
        # even when ComfyUI reuses the same layer after offloading an expert.
        key = (
            layer.weight.device,
            tensor.device,
            tensor.tensor_shape,
            tensor.size(),
            layer.dequant_dtype,
            layer.patch_dtype,
            snapshot(tensor),
        )
        entry = cache.get(layer)
        if entry is None or entry[0] != key:
            weight = decode(layer, tensor, dtype)
            cache[layer] = key, snapshot(weight), False
            return weight

        _, data, checked = entry
        host = torch.frombuffer(bytearray(data), dtype=dtype).view(tensor.tensor_shape)
        restored = host.to(tensor.device)
        if not checked:
            repeat = decode(layer, tensor, dtype)
            if snapshot(repeat) != data or snapshot(restored) != data:
                raise RuntimeError("Q3_K weights changed during host offload")
            cache[layer] = key, data, True
        return restored

    with patch.object(linear, "get_weight", read):
        yield
