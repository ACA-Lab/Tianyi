"""Export the A100 rounding differences used by AiM's FP32 decoder."""

from pathlib import Path

import numpy as np
import torch


def offsets(start, count, function, reference):
    inputs = np.arange(start, start + count, dtype=np.int32).view(np.float32)
    inputs[np.abs(inputs) >= 80] = 0
    actual = function(torch.from_numpy(inputs).cuda()).cpu().numpy()
    rounded = reference(inputs.astype(np.float64)).astype(np.float32)
    return (actual.view(np.int32) - rounded.view(np.int32)).astype(np.int8)


def main():
    folder = Path("/outputs")
    # Reciprocal square root repeats every two binary exponents.
    rsqrt = offsets(127 << 23, 1 << 24, torch.rsqrt, lambda x: 1 / np.sqrt(x))
    np.save(folder / "aim-rsqrt.npy", rsqrt)
    exp = np.lib.format.open_memmap(
        folder / "aim-exp.npy", mode="w+", dtype=np.int8, shape=(2, 32, 1 << 23)
    )
    for sign in range(2):
        for exponent in range(32):
            bits = ((102 + exponent) << 23) - (sign << 31)
            exp[sign, exponent] = offsets(bits, 1 << 23, torch.exp, np.exp)


if __name__ == "__main__":
    main()
