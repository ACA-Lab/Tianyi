"""Match the FP16 CLIP reductions in the SpatialGen text conditioner."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.spatialgen_1_0.kernels import add_values, layer_norm


@lru_cache
def tables():
    path = Path("/assets/spatialgen.npz")
    if not path.is_file():
        path = Path("/workspace/outputs/spatialgen.npz")
    with np.load(path) as data:
        return dict(data)


def exp2(x):
    x = x.numpy()
    result = np.exp2(x.astype(np.float64)).astype(np.float32)
    mask = (x <= -(2**-26)) & (x >= -125)
    indices = (-x[mask]).view(np.int32) - (101 << 23)
    result.view(np.int32)[mask] += tables()["exp2"][indices]
    return torch.from_numpy(result)


def attention_sum(weights):
    # Sum pairs in each lane before reducing the four lanes of a warp group.
    groups = weights.reshape(*weights.shape[:2], -1, 4, 2).split(4, dim=2)
    totals = []
    for group in groups:
        pairs = group.transpose(2, 3).flatten(-2).unbind(-1)
        a, b, c, d = sum(pairs).unbind(-1)
        totals.append((a + b) + (c + d))
    return sum(totals).unsqueeze(-1)


def attention(q, k, v):
    length = q.size(1)
    scores = matmul(q, pad(k, (0, 0, 0, -length % 16)).transpose(1, 2))[:, :, :length]
    scores.masked_fill_(
        torch.ones(length, length, dtype=torch.bool).triu(1), -torch.inf
    )
    scale = 1.4426950408889634 / 8
    maximum = None
    for block, values in zip(scores.split(64, dim=2), v.split(64, dim=1)):
        peak = block.amax(-1, keepdim=True)
        if maximum is not None:
            peak = peak.maximum(maximum)
        extra = -block.size(-1) % 16
        weights = pad(exp2(block * scale - peak * scale), (0, extra))
        subtotal = attention_sum(weights)
        values = pad(values, (0, 0, 0, extra))
        if maximum is None:
            output = matmul(weights.half(), values)
            total = subtotal
        else:
            factor = exp2(maximum * scale - peak * scale)
            output = add_values(weights.half(), values, output * factor)
            total = total * factor + subtotal
        maximum = peak
    return (output * total.reciprocal()).half()


def linear(x, weight):
    return matmul(x.flatten(0, 1), weight.T).reshape(*x.shape[:2], -1)


def project(layer, x):
    # Each head contributes two groups of 32 channels.
    x1, x2 = x.unflatten(-1, (16, 2, 32)).unbind(-2)
    w1, w2 = layer.weight.cpu().unflatten(-1, (16, 2, 32)).unbind(-2)
    left = linear(x1.flatten(-2), w1.flatten(-2))
    right = linear(x2.flatten(-2), w2.flatten(-2))
    return (left + layer.bias.cpu().float() + right).half()


def encode(model, ids):
    device = model.embeddings.token_embedding.weight.device
    x = model.embeddings(input_ids=ids.to(device)).cpu()
    corrections = tables()["rsqrt"]
    gelu = torch.from_numpy(tables()["gelu"])
    for block in model.encoder.layers:
        hidden = layer_norm(x, block.layer_norm1, corrections)
        attn = block.self_attn
        q, k, v = [
            project(layer, hidden).unflatten(-1, (16, 64)).transpose(1, 2)
            for layer in (attn.q_proj, attn.k_proj, attn.v_proj)
        ]
        heads = torch.stack([attention(*tensors) for tensors in zip(q, k, v)])
        x = x + project(attn.out_proj, heads.transpose(1, 2).flatten(-2))
        hidden = layer_norm(x, block.layer_norm2, corrections)
        fc1, fc2 = block.mlp.fc1, block.mlp.fc2
        hidden = (linear(hidden, fc1.weight.cpu()) + fc1.bias.cpu().float()).half()
        hidden = gelu[hidden.view(torch.int16).long() & 65535]
        parts = [
            linear(chunk, weight)
            for chunk, weight in zip(
                hidden.split(1408, -1), fc2.weight.cpu().split(1408, -1)
            )
        ]
        x = x + (torch.stack(parts).half().float().sum(0).half() + fc2.bias.cpu())
    return layer_norm(x, model.final_layer_norm, corrections)


def text_output(model, args, kwargs, output):
    ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
    cache = model.__dict__.setdefault("_spatialgen_embeddings", {})
    key = tuple(map(tuple, ids.tolist()))
    if key not in cache:
        with torch.autocast("cpu", enabled=False):
            cache[key] = encode(model.text_model, ids)
    output["last_hidden_state"] = cache[key].to(output[0])
    return output
