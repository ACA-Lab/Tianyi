"""Tile PhotoMaker's FP16 projections in the same order as the A100 kernels."""

import torch
from diffusers.models.attention import BasicTransformerBlock
from peft.tuners.lora.layer import Linear
from peft.utils.other import transpose

from .operators import project


def fuse_adapter(pipe):
    def bind(layer):
        def delta(adapter):
            left = layer.lora_A[adapter].weight
            right = layer.lora_B[adapter].weight
            # PEFT merges this adapter on the host in the A100 loader.
            product = left.new_zeros((right.size(0), left.size(1)), dtype=torch.float32)
            for col, row in zip(right.float().T, left.float()):
                product.addcmul_(col[:, None], row)
            return (
                transpose(product, layer.fan_in_fan_out) * layer.scaling[adapter]
            ).to(right.dtype)

        layer.get_delta_weight = delta

    for layer in pipe.unet.modules():
        if isinstance(layer, Linear):
            bind(layer)
    pipe.fuse_lora()


def lanes(x, weight):
    def split(values):
        shape = values.shape[:-1]
        pair = values.reshape(*shape, -1, 2, 32).transpose(-3, -2)
        return pair.reshape(*shape, 2, -1).unbind(-2)

    a, b = split(x)
    c, d = split(weight)
    return project(a, c), project(b, d)


def direct(x, weight, bias):
    y = project(x, weight)
    return (y if bias is None else y + bias.float()).half()


def paired(x, weight, bias):
    a, b = lanes(x, weight)
    return ((a if bias is None else a + bias.float()) + b).half()


def tiles(x, weight, size):
    return [project(a, b) for a, b in zip(x.split(size, -1), weight.split(size, -1))]


def rounded(size):
    def apply(x, weight, bias):
        value = sum(t.half().float() for t in tiles(x, weight, size)).half()
        return value if bias is None else value + bias

    return apply


def accumulated(size, bias_last=False):
    def apply(x, weight, bias):
        parts = tiles(x, weight, size)
        value = 0
        for part in parts[:-1]:
            value = (value + part).half().float()
        if bias_last:
            return (value + parts[-1] + bias.float()).half()
        return (value + (parts[-1] + bias.float())).half()

    return apply


def token(x, weight, bias):
    a = x.float().reshape(16, 32)
    w = weight.float().reshape(len(weight), 16, 32)
    value = x.new_zeros((len(weight), 32), dtype=torch.float32)
    for vec, row in zip(a, w.unbind(1)):
        value = torch.addcmul(value, row, vec)
    for width in (16, 8, 4, 2, 1):
        value = value[:, :width] + value[:, width:]
    return (value[:, 0] + bias.float()).half().reshape(*x.shape[:-1], len(weight))


def resample(x, weight, bias):
    size = ((x.shape[-1] + 191) // 192) * 64
    return sum(tiles(x, weight, size)).half()


def keys_values(x, weight, bias):
    first, second = tiles(x, weight, weight.size(1) // 2)
    return (first.half() + second).half()


def bind(layer, operation):
    base = getattr(layer, "base_layer", layer)
    base.forward = lambda x: operation(x.contiguous(), base.weight, base.bias)


def clip(encoder, attention, output):
    for layer in encoder.layers:
        att = layer.self_attn
        for proj in (att.q_proj, att.k_proj, att.v_proj, att.out_proj):
            bind(proj, attention)
        bind(layer.mlp.fc1, direct)
        bind(layer.mlp.fc2, output)


def install(pipe):
    clip(pipe.text_encoder.text_model.encoder, rounded(256), rounded(448))
    clip(pipe.text_encoder_2.text_model.encoder, paired, rounded(1728))
    model = pipe.id_encoder
    clip(model.vision_model.encoder, direct, accumulated(2048))
    q = model.qformer_perceiver
    bind(q.token_proj[0], token)
    bind(q.token_proj[2], paired)
    sampler = q.perceiver_resampler
    bind(sampler.proj_in, direct)
    bind(sampler.proj_out, paired)
    for attention, ff in sampler.layers:
        bind(attention.to_q, resample)
        bind(attention.to_kv, keys_values)
        bind(attention.to_out, resample)
        bind(ff[1], paired)
        bind(ff[3], resample)
    for mlp in (model.fuse_module.mlp1, model.fuse_module.mlp2):
        bind(mlp.fc1, paired)
        bind(mlp.fc2, paired)

    for block in pipe.unet.modules():
        if not isinstance(block, BasicTransformerBlock):
            continue
        wide = block.norm1.normalized_shape[0] == 1280
        for att in (block.attn1, block.attn2):
            bind(att.to_q, direct)
            kv = (
                (paired if wide else rounded(320))
                if att.to_k.in_features == 2048
                else direct
            )
            bind(att.to_k, kv)
            bind(att.to_v, kv)
            bind(att.to_out[0], direct)
        bind(block.ff.net[0].proj, accumulated(640) if wide else direct)
        bind(
            block.ff.net[2],
            accumulated(1728) if wide else accumulated(1280, bias_last=True),
        )
