"""Decode the Klein GGUF denoiser on the CPU and reuse its weights on the NPU."""

import weakref


def setup(work, config, graph):
    from flux_kv_cache_gguf import FluxKVCacheGGUF
    from gguf_nodes import dequant, ops
    from gguf_nodes.nodes import UnetLoaderGGUF

    cache = {}

    def decode(tensor, dtype=None, dequant_dtype=None):
        kind = getattr(tensor, "tensor_type", None)
        if (
            kind not in dequant.dequantize_functions
            or dequant.is_torch_compatible(tensor)
            or getattr(tensor, "patches", None)
        ):
            return dequant.dequantize_tensor(tensor, dtype, dequant_dtype)

        # A model offload can replace the packed tensor between requests.
        key = id(tensor), tensor.data_ptr(), tensor.device, dtype, dequant_dtype
        if key not in cache:
            target = dtype if dequant_dtype == "target" else dequant_dtype
            weight = dequant.dequantize(
                tensor.data.cpu(), kind, tensor.tensor_shape, dtype=target
            )
            cache[key] = weight.to(tensor.device).to(dtype)
            weakref.finalize(tensor, cache.pop, key, None)
        return cache[key]

    ops.dequantize_tensor = decode
    return {
        "UnetLoaderGGUF": UnetLoaderGGUF().load_unet,
        "FluxKVCacheGGUF": FluxKVCacheGGUF.execute,
    }
