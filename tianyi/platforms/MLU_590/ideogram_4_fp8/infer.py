"""Generate images with Ideogram 4 FP8 on MLU590."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.precision import set_precision


def load_weights(model, state_dict, device, dtype, **kwargs):
    from ideogram4.quantized_loading import (
        FP8_WEIGHT_DTYPE,
        Fp8Linear,
        load_fp8_state_dict,
    )

    # Expand E4M3 before transfer. The official loader keeps row scales in FP32.
    weights = {
        k: v.half() if v.dtype == FP8_WEIGHT_DTYPE else v for k, v in state_dict.items()
    }
    for layer in model.modules():
        if isinstance(layer, Fp8Linear):
            layer.weight = torch.empty_like(layer.weight, dtype=dtype)
    load_fp8_state_dict(model, weights, device, dtype, **kwargs)


def rms_norm(layer, x):
    if x.dtype != torch.float16 or layer.weight.dtype != torch.float16:
        return type(layer).forward(layer, x)
    values = x.float()
    norm = values * torch.rsqrt((values * values).mean(-1, keepdim=True) + layer.eps)
    return norm.half() * layer.weight


def split_qkv(layer, x):
    # The unconditional branch rounds the first half of the reduction to FP16.
    weight = layer.weight * layer.weight_scale.half().unsqueeze(1)
    left, right = x.flatten(0, 1).chunk(2, dim=1)
    w_left, w_right = weight.chunk(2, dim=1)
    first = F.linear(left.contiguous(), w_left.contiguous())
    return torch.addmm(first, right.contiguous(), w_right.contiguous().t()).view(
        *x.shape[:2], -1
    )


def configure_mlu(pipe, config, sampling):
    from ideogram4.modeling_ideogram4 import Ideogram4RMSNorm

    from tianyi.models.ideogram_4_fp8.infer import configure
    from tianyi.platforms.MLU_590.ideogram4_lora import cpu_rotary

    configure(pipe, config, sampling)
    for net in (pipe.conditional_transformer, pipe.unconditional_transformer):
        cpu_rotary(net.rotary_emb)
        for layer in net.modules():
            if isinstance(layer, Ideogram4RMSNorm):
                layer.forward = rms_norm.__get__(layer)
    for block in pipe.unconditional_transformer.layers:
        qkv = block.attention.qkv
        qkv.forward = split_qkv.__get__(qkv)


def main():
    for module in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None

    from ideogram4 import pipeline_ideogram4

    from tianyi.models.ideogram4_native import run_cli

    torch.set_num_threads(4)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/ideogram_4_fp8/config.json"
    with (
        patch.object(pipeline_ideogram4, "load_fp8_state_dict", load_weights),
        torch.inference_mode(),
    ):
        run_cli(config, __doc__, configure_mlu, device="mlu:0")


if __name__ == "__main__":
    main()
