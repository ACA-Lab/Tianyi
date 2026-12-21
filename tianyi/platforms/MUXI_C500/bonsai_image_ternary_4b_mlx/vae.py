"""Decode 128-pixel VAE tiles with the MLX half-tile cosine blend."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


def unpack(latents, w):
    x = latents.detach().cpu().transpose(1, 2).reshape(1, 128, 64, 64)
    x = x * torch.sqrt(w["bn.running_var"].view(1, 128, 1, 1) + 1e-4) + w[
        "bn.running_mean"
    ].view(1, 128, 1, 1)
    return F.pixel_shuffle(x, 2)


def load_decoder(path):
    w = load_file(str(path), device="cpu")
    return {
        k: (v.contiguous(memory_format=torch.channels_last) if v.ndim == 4 else v)
        for k, v in w.items()
        if k.startswith(("decoder.", "post_quant_conv.", "bn.running_"))
    }


def tile(z, w):
    def pair(p):
        return w[p + ".weight"], w[p + ".bias"]

    def conv(x, p):
        k, b = pair(p)
        return F.conv2d(x, k, b, padding=k.shape[2] // 2)

    def norm(x, p):
        k, b = pair(p)
        return F.group_norm(x.float(), 32, k.float(), b.float(), 1e-6).to(x.dtype)

    def res(x, p):
        y = conv(F.silu(norm(x, p + ".norm1")), p + ".conv1")
        y = conv(F.silu(norm(y, p + ".norm2")), p + ".conv2")
        return y + (x if x.size(1) == y.size(1) else conv(x, p + ".conv_shortcut"))

    x = conv(z.contiguous(memory_format=torch.channels_last), "post_quant_conv")
    x = res(conv(x, "decoder.conv_in"), "decoder.mid_block.resnets.0")
    p = "decoder.mid_block.attentions.0"
    h = norm(x, p + ".group_norm").flatten(2).transpose(1, 2)
    q, k, v = [F.linear(h, *pair(p + ".to_" + s)) for s in "qkv"]
    # Original MLX unfused single-head attention. Separate FP32 softmax.
    a = ((q * (512**-0.5)) @ k.transpose(1, 2)).float().softmax(-1).to(v.dtype)
    x = x + F.linear(a @ v, *pair(p + ".to_out.0")).transpose(1, 2).reshape_as(x)
    x = res(x, "decoder.mid_block.resnets.1")
    for i in range(4):
        p = f"decoder.up_blocks.{i}"
        for j in range(3):
            x = res(x, p + f".resnets.{j}")
        if i < 3:
            x = conv(
                F.interpolate(x, scale_factor=2, mode="nearest"),
                p + ".upsamplers.0.conv",
            )
    return conv(F.silu(norm(x, "decoder.conv_norm_out")), "decoder.conv_out")


def blend(tiles, coords):
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, 1.0, 64, dtype=np.float32) * np.pi)

    def axis(i):
        r = np.ones(128, np.float32)
        if i > 0:
            r[:64] = ramp
        if i < 112:
            r[-64:] = 1.0 - ramp
        return r

    out = np.zeros((1024, 1024, 3), np.float32)
    count = np.zeros((1024, 1024, 1), np.float32)
    for (y, x), image in zip(coords, tiles, strict=True):
        region = np.s_[8 * y : 8 * y + 128, 8 * x : 8 * x + 128]
        mask = axis(y)[:, None, None] * axis(x)[None, :, None]
        out[region] += image[0].float().numpy().transpose(1, 2, 0) * mask
        count[region] += mask
    return out / np.clip(count, 1e-6, None)


def decode(latents, weights):
    features = unpack(latents, weights)

    @torch.inference_mode()
    def render(pos):
        y, x = pos
        return tile(features[:, :, y : y + 16, x : x + 16], weights)

    coords = [(i, j) for i in range(0, 113, 8) for j in range(0, 113, 8)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = blend(pool.map(render, coords), coords)
    return Image.fromarray(
        (np.clip(result / 2 + 0.5, 0, 1) * 255).round().astype("uint8")
    )
