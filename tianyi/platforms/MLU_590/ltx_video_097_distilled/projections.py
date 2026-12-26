"""Grouped BF16 products for the T5 and LTX projections."""

import ctypes
import math
from functools import lru_cache, partial
from types import FunctionType, MethodType

import torch

from tianyi.platforms.MLU_590.ltx_video_097_dev.infer import t5_norm, t5_output


@lru_cache
def kernel(name):
    affine = name == "affine"
    library = "affine" if affine else "dot"
    function = getattr(ctypes.CDLL(f"/opt/tianyi/ltx097/{library}.so"), name)
    count = 4 if affine else 3
    function.argtypes = [ctypes.c_void_p] * count + [ctypes.c_int] * count
    function.restype = ctypes.c_int
    return function


def multiply(name, x, weight, bias=None, mode=0):
    rows, channels = x.shape[-2:]
    width = weight.size(-1)
    output = x.new_empty((*x.shape[:-1], width))
    inputs = [x, weight]
    if x.device.type != "mlu" or weight.size(-2) != channels:
        raise ValueError("Expected compatible MLU matrix operands")
    if name == "launch_heads":
        if x.shape[:2] != (1, 64) or weight.shape[:2] != (1, 64):
            raise ValueError("T5 attention requires a single sequence with 64 heads")
    elif x.numel() != rows * channels or weight.ndim != 2:
        raise ValueError("Expected a single LTX projection")
    dimensions = [rows, channels, width]
    if bias is not None:
        if bias.numel() != width:
            raise ValueError("Bias size must match the output width")
        inputs.append(bias.contiguous())
        dimensions.append(mode)
    for tensor in inputs:
        if (
            tensor.dtype != torch.bfloat16
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "Grouped projections need contiguous BF16 tensors on one MLU"
            )
    # The CNRT kernels use a separate queue and synchronize before returning.
    torch.mlu.synchronize()
    status = kernel(name)(
        *(t.data_ptr() for t in inputs), output.data_ptr(), *dimensions
    )
    if status:
        raise RuntimeError(f"{name} failed with CNRT status {status}")
    return output


class TextProjections:
    """Keep the original result for padding, which is excluded by the mask."""

    def __init__(self, mask):
        self.mask = mask

    def read_mask(self, module, args, kwargs):
        self.tokens = int(kwargs[self.mask].sum().item())

    def wrap(self, layer):
        original = layer.forward

        def project(x):
            result = original(x)
            weight = layer.weight.T.contiguous()
            valid = x[:, : self.tokens].contiguous()
            if layer.bias is None:
                values = multiply("launch_dot", valid, weight)
            else:
                values = multiply("affine", valid, weight, layer.bias)
            result[:, : self.tokens].copy_(values)
            return result

        layer.forward = project

    def matmul(self, x, weight):
        result = torch.matmul(x, weight)
        valid = x[:, :, : self.tokens].contiguous()
        result[:, :, : self.tokens].copy_(
            multiply("launch_heads", valid, weight.contiguous())
        )
        return result

    def __getattr__(self, name):
        return getattr(torch, name)


def gelu(x):
    # T5 rounds the square to BF16 before forming the cubic term.
    cubic = (x * x) * x
    return (0.5 * x) * (1.0 + torch.tanh((2 / math.pi) ** 0.5 * (x + 0.044715 * cubic)))


def prepare_text_encoder(encoder):
    ops = TextProjections("attention_mask")
    encoder.register_forward_pre_hook(ops.read_mask, with_kwargs=True)
    for block in encoder.encoder.block:
        for layer in block.layer:
            norm = layer.layer_norm
            norm.forward = MethodType(t5_norm, norm)
        dense = block.layer[1].DenseReluDense
        dense.act.forward = gelu
        dense.wo.forward = MethodType(t5_output, dense.wo)
        # Restrict the two grouped matmuls to T5 attention.
        attention = block.layer[0].SelfAttention
        original = type(attention).forward
        forward = FunctionType(
            original.__code__,
            {**original.__globals__, "torch": ops},
            original.__name__,
            original.__defaults__,
            original.__closure__,
        )
        forward.__kwdefaults__ = original.__kwdefaults__
        attention.forward = MethodType(forward, attention)
    norm = encoder.encoder.final_layer_norm
    norm.forward = MethodType(t5_norm, norm)
    for layer in encoder.modules():
        if isinstance(layer, torch.nn.Linear):
            ops.wrap(layer)


def project(layer, x, *, mode=0):
    flat = x.reshape(-1, x.size(-1)).contiguous()
    y = multiply("affine", flat, layer.weight.T.contiguous(), layer.bias, mode)
    return y.reshape(*x.shape[:-1], y.size(-1))


def normalize(layer, x, *, round_epsilon=False):
    eps = x.new_tensor(layer.eps).float() if round_epsilon else layer.eps
    values = x.float()
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return (values * scale).bfloat16() * layer.weight


def prepare_transformer(model):
    text = TextProjections("encoder_attention_mask")
    model.register_forward_pre_hook(text.read_mask, with_kwargs=True)
    # Input projection rounds before bias. Time projection 2 alternates
    # between two accumulators every 32 channels.
    model.proj_in.forward = partial(project, model.proj_in, mode=1)
    time = model.time_embed.emb.timestep_embedder
    time.linear_1.forward = partial(project, time.linear_1)
    time.linear_2.forward = partial(project, time.linear_2, mode=2)
    model.time_embed.linear.forward = partial(project, model.time_embed.linear)
    text.wrap(model.caption_projection.linear_1)
    text.wrap(model.caption_projection.linear_2)
    for block in model.transformer_blocks:
        text.wrap(block.attn2.to_k)
        text.wrap(block.attn2.to_v)
        for norm in (block.attn1.norm_q, block.attn1.norm_k, block.attn2.norm_q):
            norm.forward = partial(normalize, norm)
        norm = block.attn2.norm_k
        norm.forward = partial(normalize, norm, round_epsilon=True)

    first = model.transformer_blocks[0]
    for layer in (
        first.attn1.to_q,
        first.attn1.to_k,
        first.attn1.to_v,
        first.attn1.to_out[0],
        first.attn2.to_q,
        first.attn2.to_out[0],
        first.ff.net[0].proj,
        first.ff.net[2],
    ):
        layer.forward = partial(project, layer)
