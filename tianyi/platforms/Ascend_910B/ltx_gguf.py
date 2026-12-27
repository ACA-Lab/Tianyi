"""Cache dequantized GGUF weights in host memory during LTX sampling."""

import hashlib
from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.comfy_ltx import main


def signature(value, *, immutable=False):
    if torch.is_tensor(value):
        raw = value.as_subclass(torch.Tensor)
        try:
            version = raw._version
        except RuntimeError:
            version = None
        # Inference tensors have no version counter. A reused address alone
        # cannot distinguish weights loaded for different sampler stages.
        if immutable or version is None:
            data = raw.detach().contiguous().reshape(-1).view(torch.uint8)
            version = hashlib.sha256(data.cpu().numpy()).digest()
        identity = None if immutable else (id(value), raw.data_ptr())
        return (
            identity,
            raw.dtype,
            raw.device,
            raw.shape,
            value.shape,
            version,
            getattr(value, "tensor_type", None),
            signature(getattr(value, "patches", ())),
        )
    if isinstance(value, (list, tuple)):
        return tuple(signature(item) for item in value)
    if isinstance(value, dict):
        return tuple((key, signature(item)) for key, item in value.items())
    if hasattr(value, "weights"):
        return type(value), id(value), signature(value.weights)
    return repr(value)


def sampler(*, reuse_weights):
    cache = {}

    def sample(**inputs):
        from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced
        from gguf_nodes.ops import GGMLLayer, is_quantized

        original = GGMLLayer.cast_bias_weight

        def cast(layer, input=None, dtype=None, device=None, bias_dtype=None):
            if (
                input is None
                or input.device.type != "npu"
                or not is_quantized(layer.weight)
            ):
                return original(layer, input, dtype, device, bias_dtype)
            target = device or input.device
            key = (
                input.device,
                input.dtype,
                target,
                dtype,
                bias_dtype,
                layer.dequant_dtype,
                layer.patch_dtype,
                signature(layer.weight, immutable=reuse_weights),
                signature(layer.bias, immutable=reuse_weights),
            )
            cached = cache.get(layer)
            if cached is not None and cached[0] == key:
                return tuple(t.to(target) if t is not None else None for t in cached[1])
            pair = original(layer, input, dtype, device, bias_dtype)
            cache[layer] = (
                key,
                tuple(t.to("cpu", copy=True) if t is not None else None for t in pair),
            )
            return pair

        with patch.object(GGMLLayer, "cast_bias_weight", cast):
            try:
                return SamplerCustomAdvanced.execute(**inputs)
            finally:
                if not reuse_weights:
                    cache.clear()

    return sample


def load_unet(**inputs):
    from gguf_nodes.nodes import UnetLoaderGGUF

    return UnetLoaderGGUF().load_unet(**inputs)


def run(name, *, prompt_node, seed_nodes, save_node, native_noise, reuse_weights):
    main(
        name,
        prompt_node=prompt_node,
        seed_nodes=seed_nodes,
        save_node=save_node,
        native_noise=native_noise,
        handlers={
            "UnetLoaderGGUF": load_unet,
            "SamplerCustomAdvanced": sampler(reuse_weights=reuse_weights),
        },
    )


def load_transformer(unet_name, connector_name):
    import nodes
    from gguf_nodes.nodes import UnetLoaderGGUF

    from tianyi.models.ltx_gguf_nodes.connectors import LTX2GGUFWithConnectors

    with patch.dict(nodes.NODE_CLASS_MAPPINGS, UnetLoaderGGUF=UnetLoaderGGUF):
        return LTX2GGUFWithConnectors().load(unet_name, connector_name)


def run_with_connectors(name):
    """Load LTX-2 audio and video connectors from a separate checkpoint."""
    main(
        name,
        prompt_node="4",
        handlers={
            "LTX2GGUFWithConnectors": load_transformer,
            "SamplerCustomAdvanced": sampler(reuse_weights=False),
        },
    )
