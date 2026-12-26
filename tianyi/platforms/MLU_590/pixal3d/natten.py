"""FP32 neighborhood attention for the NAF upsampler."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _window_start(
    position, size: tl.constexpr, kernel: tl.constexpr, dilation: tl.constexpr
):
    phase = position % dilation
    same_phase_position = position // dilation
    same_phase_size = (size - 1 - phase) // dilation + 1
    start = tl.maximum(same_phase_position - kernel // 2, 0)
    start = tl.minimum(start, same_phase_size - kernel)
    return start * dilation + phase


@triton.jit
def _query_key(
    query,
    key,
    scores,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    KY: tl.constexpr,
    KX: tl.constexpr,
    DY: tl.constexpr,
    DX: tl.constexpr,
    PIXEL_GRID_X: tl.constexpr,
    SLOT_BLOCK: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
):
    pixel = tl.program_id(1) * PIXEL_GRID_X + tl.program_id(0)
    plane = (pixel // (HEIGHT * WIDTH)).to(tl.int64)
    y = (pixel // WIDTH) % HEIGHT
    x = pixel % WIDTH
    slot = tl.arange(0, SLOT_BLOCK)
    channel = tl.arange(0, CHANNEL_BLOCK)
    key_y = _window_start(y, HEIGHT, KY, DY) + (slot // KX) * DY
    key_x = _window_start(x, WIDTH, KX, DX) + (slot % KX) * DX
    key_pixel = (plane * HEIGHT + key_y) * WIDTH + key_x
    q = tl.load(query + pixel.to(tl.int64) * CHANNELS + channel, channel < CHANNELS, 0)
    k = tl.load(
        key + key_pixel[:, None] * CHANNELS + channel[None, :],
        (slot[:, None] < KY * KX) & (channel[None, :] < CHANNELS),
        0,
    )
    dot = tl.sum(k * q[None, :], axis=1)
    tl.store(scores + pixel.to(tl.int64) * KY * KX + slot, dot, slot < KY * KX)


@triton.jit
def _attention_value(
    attention,
    value,
    output,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    KY: tl.constexpr,
    KX: tl.constexpr,
    DY: tl.constexpr,
    DX: tl.constexpr,
    PIXEL_GRID_X: tl.constexpr,
    SLOT_BLOCK: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
):
    pixel = tl.program_id(1) * PIXEL_GRID_X + tl.program_id(0)
    plane = (pixel // (HEIGHT * WIDTH)).to(tl.int64)
    y = (pixel // WIDTH) % HEIGHT
    x = pixel % WIDTH
    slot = tl.arange(0, SLOT_BLOCK)
    channel = tl.program_id(2) * CHANNEL_BLOCK + tl.arange(0, CHANNEL_BLOCK)
    value_y = _window_start(y, HEIGHT, KY, DY) + (slot // KX) * DY
    value_x = _window_start(x, WIDTH, KX, DX) + (slot % KX) * DX
    value_pixel = (plane * HEIGHT + value_y) * WIDTH + value_x
    weight = tl.load(attention + pixel.to(tl.int64) * KY * KX + slot, slot < KY * KX, 0)
    neighbor = tl.load(
        value + value_pixel[:, None] * CHANNELS + channel[None, :],
        (slot[:, None] < KY * KX) & (channel[None, :] < CHANNELS),
        0,
    )
    result = tl.sum(neighbor * weight[:, None], axis=0)
    tl.store(
        output + pixel.to(tl.int64) * CHANNELS + channel, result, channel < CHANNELS
    )


def _geometry(tensor, kernel_size, dilation):
    if tensor.ndim != 5 or tensor.dtype != torch.float32 or tensor.device.type != "mlu":
        raise ValueError(
            "NAF port expects a rank-5 FP32 MLU tensor [batch, heads, y, x, channels]"
        )
    batch, heads, height, width, channels = tensor.shape
    kernel_y, kernel_x = (
        (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    )
    dilation_y, dilation_x = (
        (dilation, dilation) if isinstance(dilation, int) else dilation
    )
    if not (batch and heads and channels and kernel_y > 0 and kernel_x > 0):
        raise ValueError(
            "NAF port requires nonempty shapes and positive neighborhood dimensions"
        )
    if kernel_y % 2 != 1 or kernel_x % 2 != 1:
        raise ValueError("NAF port requires odd neighborhood dimensions")
    if not (0 < dilation_y * kernel_y <= height and 0 < dilation_x * kernel_x <= width):
        raise ValueError("dilated neighborhood exceeds the feature plane")
    return (
        batch,
        heads,
        height,
        width,
        channels,
        kernel_y,
        kernel_x,
        dilation_y,
        dilation_x,
    )


def _pixel_grid(total_pixels):
    """Factor a production pixel space into two hardware-legal grid axes."""
    root = math.isqrt(total_pixels)
    if root * root != total_pixels:
        raise ValueError("pixel space must have an exact square grid factorization")
    if root > 65535:
        raise ValueError("factorized pixel grid exceeds the MLU per-axis limit")
    return root, root


def na2d_qk(query, key, kernel_size, dilation=1):
    """Return row-major neighborhood logits with the original NATTEN layout."""
    batch, heads, height, width, channels, ky, kx, dy, dx = _geometry(
        query, kernel_size, dilation
    )
    if (
        key.shape != query.shape
        or key.device != query.device
        or key.dtype != query.dtype
    ):
        raise ValueError("NATTEN query and key must share shape, device and dtype")
    scores = query.new_empty((batch, heads, height, width, ky * kx))
    pixel_grid_x, pixel_grid_y = _pixel_grid(batch * heads * height * width)
    _query_key[(pixel_grid_x, pixel_grid_y)](
        query.contiguous(),
        key.contiguous(),
        scores,
        height,
        width,
        channels,
        ky,
        kx,
        dy,
        dx,
        pixel_grid_x,
        triton.next_power_of_2(ky * kx),
        triton.next_power_of_2(channels),
    )
    return scores


def na2d_av(attention, value, kernel_size, dilation=1):
    """Apply neighborhood weights to values, whose head width can differ from QK."""
    batch, heads, height, width, channels, ky, kx, dy, dx = _geometry(
        value, kernel_size, dilation
    )
    if (
        attention.shape != (batch, heads, height, width, ky * kx)
        or attention.device != value.device
        or attention.dtype != value.dtype
    ):
        raise ValueError(
            "NATTEN attention and value must share batch, heads, spatial shape, device and dtype"
        )
    output = value.new_empty(value.shape)
    channel_block = 64
    pixel_grid_x, pixel_grid_y = _pixel_grid(batch * heads * height * width)
    _attention_value[
        (pixel_grid_x, pixel_grid_y, triton.cdiv(channels, channel_block))
    ](
        attention.contiguous(),
        value.contiguous(),
        output,
        height,
        width,
        channels,
        ky,
        kx,
        dy,
        dx,
        pixel_grid_x,
        triton.next_power_of_2(ky * kx),
        channel_block,
    )
    return output
