"""Match the Wan 1.3B projections used for four-step CausVid sampling."""

from types import MethodType

import torch

from .ops import layer_norm, project, qk_norm, table


def embed_patches(layer, latent):
    x = (
        latent.cpu()
        .reshape(16, 5, 16, 2, 16, 2)
        .permute(1, 2, 4, 3, 5, 0)
        .reshape(-1, 64)
    )
    weight = layer.weight.cpu().squeeze(2).permute(0, 2, 3, 1).reshape(1536, 64)
    out = project(x, weight.T).bfloat16() + layer.bias.cpu()
    return out.T.contiguous().view(1, 1536, 5, 16, 16).to(latent.device)


def linear(layer, hidden):
    x = hidden.cpu().reshape(-1, hidden.size(-1))
    weight = layer.weight.cpu()
    bias = layer.bias.cpu().float()
    # Round between the three partial products in the FFN down projection.
    width = 3008 if x.size(1) == 8960 else x.size(1)
    out = 0
    for start in range(0, x.size(1), width):
        chunk = slice(start, start + width)
        part = project(x[:, chunk], weight[:, chunk].T)
        if chunk.stop >= x.size(1):
            out = out + (part + bias)
        else:
            out = (out + part).bfloat16().float()
    return out.bfloat16().view(*hidden.shape[:-1], -1).to(hidden.device)


def output_projection(layer, hidden):
    x = hidden.cpu().reshape(1280, 1536)
    weight = layer.weight.cpu()
    even, odd = torch.arange(1536).view(-1, 2, 32).transpose(0, 1).reshape(2, -1)
    left = project(x[:, even], weight[:, even].T)
    right = project(x[:, odd], weight[:, odd].T)
    out = left + layer.bias.cpu().float() + right
    return out.bfloat16()[None].to(hidden.device)


def time_embedding(layer, hidden):
    x = hidden.cpu().float()
    weight = layer.weight.cpu().float()
    sums = torch.zeros(layer.out_features, 32)
    for start in range(0, layer.in_features, 32):
        part = slice(start, start + 32)
        sums = (weight[:, part].double() * x[:, part] + sums).float()
    while sums.size(-1) > 1:
        sums = sum(sums.chunk(2, -1))
    return (sums[:, 0] + layer.bias.cpu().float()).bfloat16()[None].to(hidden.device)


def text_embedding(layer, hidden):
    x = linear(layer.linear_1, hidden.cpu())
    x = torch.nn.functional.gelu(x.float(), approximate="tanh").bfloat16()
    return linear(layer.linear_2, x).to(hidden.device)


def activation(layer, hidden):
    values = layer.proj(hidden).cpu().contiguous()
    return table("gelu")[values.view(torch.int16).long() & 65535].to(hidden.device)


def configure_transformer(model):
    model.patch_embedding.forward = MethodType(embed_patches, model.patch_embedding)
    cond = model.condition_embedder
    sinusoid = cond.timesteps_proj.forward
    cond.timesteps_proj.forward = lambda t: sinusoid(t.cpu()).to(t.device)
    for layer in (cond.time_embedder.linear_1, cond.time_embedder.linear_2):
        layer.forward = MethodType(time_embedding, layer)
    cond.time_proj.forward = MethodType(linear, cond.time_proj)
    cond.text_embedder.forward = MethodType(text_embedding, cond.text_embedder)
    for block in model.blocks:
        for norm in (block.norm1, block.norm2, block.norm3):
            norm.forward = MethodType(layer_norm, norm)
        for attention in (block.attn1, block.attn2):
            for norm in (attention.norm_q, attention.norm_k):
                norm.forward = MethodType(qk_norm, norm)
            for layer in (
                attention.to_q,
                attention.to_k,
                attention.to_v,
                attention.to_out[0],
            ):
                layer.forward = MethodType(linear, layer)
        for layer in (block.ffn.net[0].proj, block.ffn.net[2]):
            layer.forward = MethodType(linear, layer)
        block.ffn.net[0].forward = MethodType(activation, block.ffn.net[0])
    model.norm_out.forward = MethodType(layer_norm, model.norm_out)
    model.proj_out.forward = MethodType(output_projection, model.proj_out)
