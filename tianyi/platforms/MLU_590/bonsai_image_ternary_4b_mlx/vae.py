"""Decode the full Bonsai VAE in 128-pixel tiles with 64 pixels of overlap."""

import numpy as np
import torch
import torch.nn.functional as F

from .transformer import attention


def blend(latent, decode_tile):
    # A tile spans 16 latent pixels. Adjacent tiles share eight.
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, 1, 64, dtype=np.float32) * np.pi)
    image = np.zeros((1024, 1024, 3), np.float32)
    count = np.zeros((1024, 1024, 1), np.float32)

    def window(offset):
        w = np.ones(128, np.float32)
        if offset > 0:
            w[:64] = ramp
        if offset < 112:
            w[-64:] = 1.0 - ramp
        return w

    for y in range(0, 113, 8):
        for x in range(0, 113, 8):
            tile = decode_tile(latent[:, :, y : y + 16, x : x + 16])
            pixels = tile.float().cpu().numpy()[0].transpose(1, 2, 0)
            weight = (window(y)[:, None] * window(x)[None, :])[:, :, None]
            region = np.s_[y * 8 : y * 8 + 128, x * 8 : x * 8 + 128]
            image[region] += pixels * weight
            count[region] += weight
    return torch.from_numpy(image / count)


def decode(raw, x):
    mean = raw["bn.running_mean"][None, :, None, None]
    std = (raw["bn.running_var"][None, :, None, None] + 1e-4).sqrt()
    z = x.transpose(1, 2).reshape(1, 128, 64, 64) * std + mean
    z = (
        z.reshape(1, 32, 2, 2, 64, 64)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(1, 32, 128, 128)
    )

    def pair(name):
        return raw[name + ".weight"], raw[name + ".bias"]

    def conv(h, name):
        k, b = pair(name)
        return F.conv2d(h, k, b, padding=k.shape[-1] // 2)

    def norm(h, name):
        k, b = pair(name)
        return F.group_norm(h.float(), 32, k.float(), b.float(), 1e-6).to(
            torch.bfloat16
        )

    def res(h, name):
        y = conv(F.silu(norm(h, name + ".norm1")), name + ".conv1")
        y = conv(F.silu(norm(y, name + ".norm2")), name + ".conv2")
        if y.shape[1] != h.shape[1]:
            h = conv(h, name + ".conv_shortcut")
        return y + h

    def tile(a):
        h = conv(conv(a, "post_quant_conv"), "decoder.conv_in")
        p = "decoder.mid_block."
        h = res(h, p + "resnets.0")
        att = p + "attentions.0."
        y = norm(h, att + "group_norm").flatten(2).transpose(1, 2)
        q, k, v = [F.linear(y, *pair(att + "to_" + n))[:, None] for n in "qkv"]
        y = attention(q, k, v, scale=q.shape[-1] ** -0.5)[:, 0]
        h = h + F.linear(y, *pair(att + "to_out.0")).transpose(1, 2).reshape_as(h)
        h = res(h, p + "resnets.1")
        for i in range(4):
            p = f"decoder.up_blocks.{i}."
            for j in range(3):
                h = res(h, p + f"resnets.{j}")
            if i < 3:
                h = conv(
                    h.repeat_interleave(2, 2).repeat_interleave(2, 3),
                    p + "upsamplers.0.conv",
                )
        return conv(F.silu(norm(h, "decoder.conv_norm_out")), "decoder.conv_out")

    rgb = blend(z, tile)
    return ((rgb / 2 + 0.5).clip(0, 1).numpy() * 255).round().astype("uint8")
