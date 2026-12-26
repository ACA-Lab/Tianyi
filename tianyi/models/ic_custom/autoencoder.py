"""Bound the IC-Custom autoencoder workspace for full-size benchmark inputs."""

from types import MethodType

import torch
import torch.nn.functional as F
from ic_custom.modules import autoencoder

TILE_ROWS = 32
SWISH_CHUNK = 1048576


def chunked_swish(x):
    flat = x.view(-1)
    for chunk in flat.split(SWISH_CHUNK):
        chunk.mul_(torch.sigmoid(chunk))
    return x


def encode(self, x):
    h = self.conv_in(x)
    for index, level in enumerate(self.down):
        for block_index, block in enumerate(level.block):
            h = block(h)
            if len(level.attn) > 0:
                h = level.attn[block_index](h)
        if index != self.num_resolutions - 1:
            h = level.downsample(h)
    h = self.mid.block_1(h)
    h = self.mid.attn_1(h)
    h = self.mid.block_2(h)
    return self.conv_out(autoencoder.swish(self.norm_out(h)))


def convolve_rows(conv, x, *, scale):
    batch, _, height, width = x.shape
    height, width = scale * height, scale * width
    output = x.new_empty((batch, conv.out_channels, height, width))
    for start in range(0, height, TILE_ROWS):
        stop = min(start + TILE_ROWS, height)
        halo_start, halo_stop = max(start - 1, 0), min(stop + 1, height)
        source_start = halo_start // scale
        source_stop = (halo_stop + scale - 1) // scale
        band = x[:, :, source_start:source_stop, :]
        if scale == 2:
            band = F.interpolate(
                band, size=(scale * (source_stop - source_start), width), mode="nearest"
            )
            offset = scale * source_start
            band = band[:, :, halo_start - offset : halo_stop - offset, :]
        band = F.pad(band, (1, 1, int(start == 0), int(stop == height)))
        output[:, :, start:stop, :].copy_(
            F.conv2d(
                band,
                conv.weight,
                conv.bias,
                stride=conv.stride,
                dilation=conv.dilation,
                groups=conv.groups,
            )
        )
    return output


def decode_conv(self, x):
    return convolve_rows(self, x, scale=1)


def decode_upsample(self, x):
    return convolve_rows(self.conv, x, scale=2)


def reduce_workspace(model, *, inplace_swish=True):
    if inplace_swish:
        autoencoder.swish = chunked_swish
    model.encoder.forward = MethodType(encode, model.encoder)
    for module in model.decoder.modules():
        if isinstance(module, autoencoder.Upsample):
            module.forward = MethodType(decode_upsample, module)
        elif isinstance(module, torch.nn.Conv2d) and module.kernel_size == (3, 3):
            module.forward = MethodType(decode_conv, module)
