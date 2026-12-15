"""Export A100 sine and cosine rounding for the Philox Box-Muller transform."""

import numpy as np
import torch
from torch.cuda.jiterator import _create_jit_fn


def capture(function):
    # Keep only the inputs where the rounded result changes.
    mantissa = torch.arange(1 << 23, dtype=torch.int32, device="cuda")
    runs = []
    for exponent in range(-32, 3):
        start = (exponent + 127) << 23
        angles = (mantissa + start).view(torch.float32)
        values = function(angles).view(torch.int32).cpu().numpy()
        offsets = np.flatnonzero(np.diff(values, prepend=np.int32(-1))).astype(np.int32)
        runs.append(np.stack((offsets + start, values[offsets])))
    return np.diff(np.concatenate(runs, axis=1), axis=1, prepend=np.int32(0))


if __name__ == "__main__":
    sine = _create_jit_fn("template <typename T> T sine(T x) { return __sinf(x); }")
    cosine = _create_jit_fn("template <typename T> T cosine(T x) { return __cosf(x); }")
    np.savez_compressed(
        "/outputs/a100-trig.npz", sin=capture(sine), cos=capture(cosine)
    )
