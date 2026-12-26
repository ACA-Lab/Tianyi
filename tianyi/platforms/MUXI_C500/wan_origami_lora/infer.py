"""Generate origami videos with Wan2.1 and the Origami LoRA on MetaX C500."""

import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.wan import pipeline_wan
from diffusers.utils.torch_utils import randn_tensor
from torch import matmul
from transformers.models.umt5.modeling_umt5 import UMT5Attention, UMT5DenseGatedActDense

from tianyi.models.wan_origami_lora import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


def attention_product(left, right):
    return matmul(left.float(), right.float()).to(left.dtype)


def attention(forward, *args, **kwargs):
    with patch.object(torch, "matmul", attention_product):
        return forward(*args, **kwargs)


def gelu(x):
    cube = x.float().pow(3.0).to(x.dtype)
    return (
        0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * cube)))
    )


def load_pipeline(config):
    pipe = infer.load_origami(config)
    # Round the UMT5 attention products and GELU cube back to BF16 after each operation.
    for layer in pipe.text_encoder.modules():
        if isinstance(layer, UMT5Attention):
            layer.forward = partial(attention, layer.forward)
        elif isinstance(layer, UMT5DenseGatedActDense):
            layer.act.forward = gelu
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_wan, "randn_tensor", draw_noise):
        infer.run_cli(
            load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            save_video=infer.export_to_video,
        )
