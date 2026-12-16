"""Reproduce the C500 LDM sampler's 23-bit phase reduction."""

import numpy as np

from tianyi.platforms.MUXI_C500._philox import philox_words


def sine(phase, quarter_turns=0):
    # Fold the four quadrants onto the first, truncating the phase to 23 bits.
    scaled = phase.astype(np.float64) * float(np.float32(2 / np.pi))
    value = scaled.astype(np.float32)
    value = np.where(value > scaled, np.nextafter(value, np.float32(0)), value)
    unit = 1 << 23
    index = (value * unit).astype(np.int64) + quarter_turns * unit
    fraction = np.where(index & unit, ~index, index) & (unit - 1)
    angle = fraction * np.pi / (2 * unit)
    sign = np.where(index & (2 * unit), -1.0, 1.0)

    # Apply the cubic correction in each interval, with a separate fit near zero.
    width = np.pi / 128
    center = (np.floor(angle / width) + 0.5) * width
    delta = angle - center
    correction = (delta**3 - 0.75 * (width / 2) ** 2 * delta) * np.cos(center) / 6
    shift = np.sqrt(3.0) / 2
    t = (1 + shift) * (angle / width) - shift
    first = width**3 * (4 * t**3 - 3 * t) / (24 * (1 + shift) ** 3)
    return ((np.sin(angle) + np.where(angle < width, first, correction)) * sign).astype(
        np.float32
    )


def normal(seed, offset, count):
    x, y = philox_words(seed, offset, count)
    uniform = (x.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    radius = np.sqrt(-2 * np.log2(uniform) * np.float32(np.log(2)))
    step = float(np.float32(2 * np.pi / 2**32))
    phase = ((y.astype(np.float32).astype(np.float64) + 0.5) * step).astype(np.float32)
    return (radius * sine(phase)).astype(np.float16)
