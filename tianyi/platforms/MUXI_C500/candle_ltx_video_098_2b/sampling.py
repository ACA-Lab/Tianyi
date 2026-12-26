"""Candle's PCG32 initial noise and seven-step flow schedule."""

import numpy as np


def uniforms(seed):
    state = 0
    increment = (1442695040888963407 << 1) | 1
    mask = (1 << 64) - 1

    def draw():
        nonlocal state
        old = state
        state = (old * 6364136223846793005 + increment) & mask
        value = (((old >> 18) ^ old) >> 27) & 0xFFFFFFFF
        rotation = old >> 59
        word = (value >> rotation) | (value << (-rotation & 31))
        return ((word & 0xFFFFFFFF) >> 8) * 2**-24

    draw()
    state = (state + seed) & mask
    draw()
    while True:
        first = draw()
        if first > 1e-7:
            yield first
            yield draw()


def initial_noise(seed, shape):
    pairs = np.fromiter(uniforms(seed), dtype=np.float32, count=np.prod(shape)).reshape(
        -1, 2
    )
    radius = np.sqrt(-2 * np.log(pairs[:, 0]))
    angle = np.float32(2 * np.pi) * pairs[:, 1]
    return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=1).reshape(
        shape
    )


def flow_steps():
    sigmas = np.array(
        [1, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725], dtype=np.float32
    )
    # Candle applies the shift in FP32 before stretching the final sigma to 0.1.
    sigmas = 1 / (1 + (1 / sigmas - 1))
    sigmas = 1 - (1 - sigmas) / ((1 - sigmas[-1:]) / np.float32(0.9))
    timesteps = (sigmas * 1000).astype(np.int32)
    deltas = np.diff(sigmas, append=np.float32(0))
    return zip(timesteps.tolist(), deltas.tolist(), strict=True)
