"""Restore scanned and chunked parameter arrays from Flax msgpack."""

import msgpack
import numpy as np


def decode_ext(code, data):
    if code in (1, 3):
        shape, dtype, buf = msgpack.unpackb(data, raw=True)
        name = dtype.decode() if isinstance(dtype, bytes) else dtype
        if name == "bfloat16":
            import ml_dtypes

            dt = ml_dtypes.bfloat16
        else:
            dt = np.dtype(name)
        arr = np.frombuffer(buf, dtype=dt).reshape(shape)
        return arr[()] if code == 3 else arr
    if code == 2:
        a, b = msgpack.unpackb(data)
        return complex(a, b)
    return msgpack.ExtType(code, data)


def unchunk(x):
    if isinstance(x, dict) and x.get("__msgpack_chunked_array__"):
        shape = tuple(x["shape"][str(i)] for i in range(len(x["shape"])))
        return np.concatenate(
            [x["chunks"][str(i)] for i in range(len(x["chunks"]))]
        ).reshape(shape)
    if isinstance(x, dict):
        return {k: unchunk(v) for k, v in x.items()}
    return x


def restore(encoded):
    return unchunk(msgpack.unpackb(encoded, ext_hook=decode_ext, raw=False))


def flatten(d, sep=".", prefix=""):
    out = {}
    for key, value in d.items():
        name = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten(value, sep, name))
        else:
            out[name] = value
    return out
