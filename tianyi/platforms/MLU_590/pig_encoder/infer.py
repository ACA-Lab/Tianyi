"""Encode text with the Pig GGUF conditioner on MLU590."""

from functools import cache
from importlib import import_module

import torch

from tianyi.models.pig_encoder import infer
from tianyi.platforms.MLU_590.precision import set_precision


@cache
def _adapt_linear():
    import comfy.ops

    linear = import_module("calcuis-gguf.pig").GGMLOps.Linear
    original = linear.forward_ggml_cast_weights

    def forward(
        layer,
        input,
        input_act=None,
        act_weight=None,
        act_eps=0.0,
        residual=None,
        residual_scale=None,
    ):
        if input_act is None and residual is None and residual_scale is None:
            return original(layer, input)
        weight, bias = layer.cast_bias_weight(input)
        return comfy.ops.linear_input_act_(
            input,
            weight,
            bias,
            input_act,
            act_weight,
            act_eps,
            residual,
            residual_scale,
        )

    linear.forward_ggml_cast_weights = forward


def load_encoder():
    set_precision()
    _adapt_linear()
    return infer.load_encoder(torch.mlu.manual_seed_all, pool_on_cpu=True)


if __name__ == "__main__":
    with torch.inference_mode():
        infer.main(load_encoder)
