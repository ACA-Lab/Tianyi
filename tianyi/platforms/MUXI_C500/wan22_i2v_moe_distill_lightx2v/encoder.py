"""Match Wan's A100 image conditioning while keeping LightX2V's frame cache."""

from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .attention import attention
from .convolution import causal, pointwise, rms, spatial, stem, temporal


def expand(tile, height, width):
    # The blank frames have a uniform interior. Keep both convolution borders.
    for axis, size in ((-2, height), (-1, width)):
        n = tile.size(axis)
        i = torch.arange(size, device=tile.device)
        indices = torch.where(i < n // 2, i, (i - size + n).clamp_min(n // 2))
        tile = tile.index_select(axis, indices)
    return tile


def blank_frames(encoder):
    x = encoder.conv1.bias.cpu().reshape(-1, 1, 1).expand(-1, 64, 64).contiguous()
    tiles = {}
    for i, block in enumerate(encoder.downsamples):
        if i in (2, 5, 8):
            padded = F.pad(x[None], (0, 1, 0, 1))
            x = spatial(padded, block.resample[1])[:, 0]
            if i != 2:
                x = temporal(x[:, None].expand(-1, 3, -1, -1), block.time_conv)[:, 0]
                x = expand(x, 32, 32)
        else:
            shortcut = pointwise(x, block.shortcut) if i in (3, 6) else x
            layers = block.residual
            for norm, conv in ((0, 2), (3, 6)):
                x = rms(x, layers[norm].gamma.cpu())
                frame = F.silu(x.float()).bfloat16()[:, None]
                x = causal(frame, layers[conv], frame.expand(-1, 2, -1, -1))[:, 0]
                if i in (0, 1) and conv == 2:
                    tiles[layers[conv]] = x
            x = x + shortcut
        tiles[block] = x
    return tiles


def reduce_layer(layer, args, output):
    x = args[0][0].cpu()
    if hasattr(layer, "gamma"):
        y = torch.cat([rms(t, layer.gamma.cpu()) for t in x.split(1, 1)], 1)
    elif isinstance(layer, torch.nn.SiLU):
        y = F.silu(x.float()).bfloat16()
    elif layer.kernel_size == (1, 1, 1):
        y = pointwise(x, layer)
    elif layer.kernel_size == (3, 1, 1):
        y = temporal(x, layer)
    else:
        history = args[1][0].cpu() if args[1] is not None else None
        y = causal(x, layer, history)
    return y[None]


def downsample(layer, args, output):
    return spatial(args[0].cpu(), layer).transpose(0, 1)


def encode(original, vae, *args, **kwargs):
    encoder = vae.encoder
    blocks = encoder.downsamples
    chunk = -1

    def advance(module, inputs):
        nonlocal chunk
        chunk += 1

    with ExitStack() as stack, torch.no_grad(), torch.autocast("cpu", enabled=False):
        tiles = blank_frames(encoder)
        stack.enter_context(encoder.register_forward_pre_hook(advance))

        def bind(layer, stop=None, operation=reduce_layer):
            def apply(module, inputs, output):
                if stop is None or chunk < stop:
                    return torch.empty_like(output).copy_(
                        operation(module, inputs, output)
                    )

            stack.enter_context(layer.register_forward_hook(apply))

        def fill(layer, first, period=1, stop=None):
            def replace(module, inputs, output):
                # The first chunk contains frame 0, then four frames per chunk.
                count = (4 * chunk - first) // period + 1
                if count <= 0 or (stop is not None and chunk >= stop):
                    return
                tile = expand(tiles[module], *output.shape[-2:])
                output[:, :, -count:].copy_(tile[None, :, None])

            stack.enter_context(layer.register_forward_hook(replace))

        bind(encoder.conv1, 2, stem)
        # Each causal convolution extends the image's influence by two frames.
        # The first two blocks transition to blank input within a chunk.
        for index, stops in enumerate(((1, 1, 2, 3, 3, 3), (3, 3, 3, 4, 4, 4))):
            layers = blocks[index].residual
            for j, stop in zip((0, 1, 2, 3, 4, 6), stops, strict=True):
                bind(layers[j], stop)
            fill(layers[2], 5 + 4 * index, stop=3 + index)
        fill(blocks[0], 7, stop=4)
        bind(blocks[2].resample[1], 4, downsample)
        fill(blocks[2], 11)

        def residual(block, stop=None):
            if not isinstance(block.shortcut, torch.nn.Identity):
                bind(block.shortcut, stop)
            for j in (0, 1, 2, 3, 4, 6):
                bind(block.residual[j], stop)

        for i, first in enumerate((15, 19, 22, 30, 38, 44, 60, 76), 3):
            block = blocks[i]
            period = 1 if i < 5 else 2 if i < 8 else 4
            stop = (first + 3) // 4 + int(i in (3, 4))
            if i in (5, 8):
                bind(block.resample[1], stop, downsample)
                bind(block.time_conv, stop)
            else:
                residual(block, stop)
            fill(block, first, period, stop=6 if i == 3 else None)

        before, attn, after = encoder.middle
        residual(before)
        stack.enter_context(patch.object(attn, "forward", partial(attention, attn)))
        residual(after)
        for layer in encoder.head:
            bind(layer)
        bind(vae.conv1)
        return original(vae, *args, **kwargs)
