"""Generate images with the lllyasviel mirror of FLUX.1 Dev Q4_K_S."""

from functools import partial
from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.comfy_flux import load_gguf, render
from tianyi.platforms.Ascend_910B.comfy_sd import main


def rms_norm(x, weight, eps):
    # PyTorch 2.6 rounds epsilon to the input dtype before FP32 accumulation.
    eps = (
        torch.finfo(x.dtype).eps
        if eps is None
        else float(torch.tensor(eps, dtype=x.dtype))
    )
    values = x.contiguous().float()
    scale = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    normalized = (values * scale).to(x.dtype)
    return normalized if weight is None else normalized * weight


def generate(graph, requests):
    import comfy.ops as ops

    norm = ops.disable_weight_init.RMSNorm
    original = norm.forward

    def forward(layer, x):
        if x.device.type != "npu" or x.dtype != torch.bfloat16:
            return original(layer, x)
        ops.run_every_op()
        if layer.comfy_cast_weights or layer.weight_function or layer.bias_function:
            source = layer if layer.weight is not None else None
            with ops.CastBiasWeightContext(source, x, offloadable=True) as (weight, _):
                return rms_norm(x, weight, layer.eps)
        return rms_norm(x, layer.weight, layer.eps)

    with patch.object(norm, "forward", forward):
        render(graph, requests, partial(load_gguf, cast_unquantized=True))


if __name__ == "__main__":
    main("lllyasviel_flux_dev_q4_k_s", generate)
