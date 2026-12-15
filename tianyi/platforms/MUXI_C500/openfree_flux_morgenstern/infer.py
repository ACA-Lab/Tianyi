"""Run the FLUX Morgenstern LoRA with CPU T5 projections on MetaX C500."""

import ctypes
from functools import partial
from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
import torch
from accelerate.hooks import remove_hook_from_module
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.openfree_flux_morgenstern import infer
from tianyi.models.text_to_image import generate_image
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise

project = ctypes.CDLL("/opt/tianyi/morgenstern-t5.so").project
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
project.restype = None


def matmul(x, weight):
    rows, width = x.shape[-2:]
    channels = weight.size(0)
    if x.shape[0] != 1 or width % 8 or channels % 16 or weight.size(1) != width:
        raise ValueError("Expected a single T5 sequence and 8 × 16 projection tiles")
    inputs = x.cpu().float().contiguous()
    packed = (
        weight.cpu()
        .reshape(channels // 16, 16, width)
        .transpose(1, 2)
        .contiguous()
        .float()
    )
    result = torch.empty(1, rows, channels, device="cpu", dtype=torch.float32)
    project(
        inputs.data_ptr(), packed.data_ptr(), result.data_ptr(), rows, width, channels
    )
    return result


def linear(layer, x):
    return matmul(x, layer.weight).bfloat16()


def output_projection(layer, x):
    total = 0
    for start, end in ((0, 3456), (3456, 6912), (6912, 10240)):
        part = matmul(x[..., start:end], layer.weight[:, start:end])
        total = (total + part).bfloat16().float()
    return total.bfloat16()


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    encoder = pipe.text_encoder_2
    remove_hook_from_module(encoder, recurse=True)
    encoder.to("cpu")
    for block in encoder.encoder.block:
        attention = block.layer[0].SelfAttention
        dense = block.layer[1].DenseReluDense
        for layer in (
            attention.q,
            attention.k,
            attention.v,
            attention.o,
            dense.wi_0,
            dense.wi_1,
        ):
            layer.forward = partial(linear, layer)
        dense.wo.forward = partial(output_projection, dense.wo)

    encode = encoder.forward

    def encode_on_cpu(input_ids, output_hidden_states=False):
        states = encode(input_ids.cpu(), output_hidden_states=output_hidden_states)[0]
        return (states.to(input_ids.device),)

    encoder.forward = encode_on_cpu
    return pipe


def generate(pipe, prompt, **kwargs):
    # Diffusers reinstalls the offload hooks after each image.
    remove_hook_from_module(pipe.text_encoder_2, recurse=True)
    pipe.text_encoder_2.to("cpu")
    return generate_image(pipe, prompt, **kwargs)


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_flux, "randn_tensor", initial_noise):
        infer.run_cli(
            load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
