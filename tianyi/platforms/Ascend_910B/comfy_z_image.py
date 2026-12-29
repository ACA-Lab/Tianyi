"""Use native RoPE for Z-Image and dequantize GGUF weights on CPU."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.comfy_sd import cpu_sampling


def cpu_decoder(ops):
    decode = ops.dequantize_tensor
    weights = {}

    def unpack(tensor, dtype=None, dequant_dtype=None):
        if not ops.is_quantized(tensor) or tensor.device.type == "cpu":
            return decode(tensor, dtype, dequant_dtype)

        # Keep the packed tensor alive so its address cannot be reused after offload.
        key = (
            tensor.device,
            tensor.data_ptr(),
            tensor.tensor_type,
            tuple(tensor.tensor_shape),
            dtype,
            dequant_dtype,
        )
        if key not in weights:
            value = decode(tensor.to("cpu"), dtype, dequant_dtype)
            if isinstance(value, ops.GGMLTensor):
                value = value.as_subclass(torch.Tensor)
            weights[key] = tensor, value.to(tensor.device)
        return weights[key][1]

    return unpack


@contextmanager
def z_image_sampling():
    import comfy.ldm.flux.math as flux
    import comfy.ldm.lumina.model as lumina

    with (
        cpu_sampling(),
        patch.object(lumina, "apply_rope", flux._apply_rope),
        patch.object(flux, "apply_rope1", flux._apply_rope1),
    ):
        yield


@contextmanager
def gguf_sampling():
    import nodes
    from gguf_nodes import ops
    from gguf_nodes.nodes import UnetLoaderGGUF

    with (
        z_image_sampling(),
        patch.dict(nodes.NODE_CLASS_MAPPINGS, UnetLoaderGGUF=UnetLoaderGGUF),
        patch.object(ops, "dequantize_tensor", cpu_decoder(ops)),
    ):
        yield
