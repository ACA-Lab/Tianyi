"""Animate a portrait with Remade Laughing on Ascend 910B."""

from types import MethodType

from torch.nn.functional import linear

from tianyi.platforms.Ascend_910B.wan21_i2v import run


def time_linear(layer, x):
    # Wan computes the time embedding in FP32 and keeps the weights in BF16.
    return linear(x, layer.weight.float(), layer.bias.float())


def prepare_transformer(transformer):
    for name in ("time_embedding.0", "time_embedding.2", "time_projection.1"):
        layer = transformer.get_submodule(name)
        layer.forward = MethodType(time_linear, layer)


if __name__ == "__main__":
    run("remade_laughing", __doc__, prepare_transformer)
