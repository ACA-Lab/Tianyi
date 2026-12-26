"""Preserve UMT5's BF16 reduction order on the host."""

from types import FunctionType, MethodType

import torch

from .ops import kernels


def text_mm(x, weight):
    x = x.contiguous()
    weight = weight.contiguous()
    rows, inner = x.shape
    if (
        inner % 8
        or weight.size(1) != inner
        or any(t.dtype != torch.float32 or t.device.type != "cpu" for t in (x, weight))
    ):
        raise ValueError(
            "Expected FP32 host matrices with matching eight-element groups"
        )
    out = torch.empty(rows, len(weight))
    kernels().text_mm(
        x.data_ptr(), weight.data_ptr(), out.data_ptr(), rows, len(weight), inner
    )
    return out


def projection(layer, hidden):
    rows, width = layer.weight.shape
    chunk = width if rows == 10240 else ((width + 383) // 384) * 128
    # Padding tokens share an embedding. Compute their projection once.
    unique, index = torch.unique(
        hidden.cpu().float().reshape(-1, width), dim=0, return_inverse=True
    )
    weight = layer.weight.cpu()
    result = torch.zeros(len(unique), rows)
    for start in range(0, width, chunk):
        part = slice(start, start + chunk)
        value = text_mm(unique[:, part], weight[:, part].float())
        result = (result + value).bfloat16().float()
    return result[index].view(1, 512, rows).bfloat16().to(hidden.device)


class AttentionOps:
    def __getattr__(self, name):
        return getattr(torch, name)

    def matmul(self, a, b):
        left = a[0].cpu().float()
        right = b[0].transpose(-1, -2).cpu().float()
        out = torch.stack([text_mm(x, w) for x, w in zip(left, right)])
        return out.bfloat16().unsqueeze(0).to(a.device)


class AttentionFunctions:
    def __getattr__(self, name):
        return getattr(torch.nn.functional, name)

    def softmax(self, scores, dim):
        return torch.nn.functional.softmax(scores.cpu(), dim=dim).to(scores.device)


class AttentionNN:
    functional = AttentionFunctions()

    def __getattr__(self, name):
        return getattr(torch.nn, name)


def configure_block(block):
    attention = block.layer[0].SelfAttention
    # Only this UMT5 forward uses the host matmul and softmax.
    forward = attention.forward.__func__
    namespace = dict(forward.__globals__, torch=AttentionOps(), nn=AttentionNN())
    local = FunctionType(
        forward.__code__,
        namespace,
        forward.__name__,
        forward.__defaults__,
        forward.__closure__,
    )
    local.__kwdefaults__ = forward.__kwdefaults__
    attention.forward = MethodType(local, attention)
    dense = block.layer[1].DenseReluDense
    gelu = dense.act.forward
    dense.act.forward = lambda x: gelu(x.cpu()).to(x.device)
    for layer in (
        attention.q,
        attention.k,
        attention.v,
        attention.o,
        dense.wi_0,
        dense.wi_1,
        dense.wo,
    ):
        layer.forward = MethodType(projection, layer)
