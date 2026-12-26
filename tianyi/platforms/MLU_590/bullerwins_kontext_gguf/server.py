"""Apply the BF16 bias after the GGUF projection in ComfyUI."""

import sys

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    import nodes

    init_nodes = nodes.init_extra_nodes

    async def load_nodes(*args, **kwargs):
        result = await init_nodes(*args, **kwargs)
        loader = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]
        linear = sys.modules[loader.__module__].GGMLOps.Linear
        split_bias(linear)
        return result

    nodes.init_extra_nodes = load_nodes


def split_bias(linear):
    original = linear.forward_ggml_cast_weights

    def project(layer, x):
        if x.dtype != torch.bfloat16 or layer.bias is None:
            return original(layer, x)
        weight, bias = layer.cast_bias_weight(x)
        return torch.nn.functional.linear(x, weight).add_(bias)

    linear.forward_ggml_cast_weights = project


if __name__ == "__main__":
    run(prepare, convolution_tf32=False)
