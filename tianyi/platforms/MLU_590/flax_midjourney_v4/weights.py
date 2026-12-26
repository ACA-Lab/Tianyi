"""Load the original FP32 Flax arrays into the matching Torch layers."""

import re

import msgpack
import numpy as np
import torch


def read_array(code, data):
    if code not in (1, 3):
        raise ValueError(f"Unsupported Flax msgpack extension {code}")
    shape, dtype, buffer = msgpack.unpackb(data, raw=False)
    if dtype != "float32":
        raise ValueError(f"Expected FP32 Flax weights, got {dtype}")
    value = np.frombuffer(buffer, dtype=np.float32).reshape(shape)
    return value[()] if code == 3 else value


def arrays(state, prefix=()):
    for name, value in state.items():
        path = (*prefix, name)
        if isinstance(value, dict) and value.get("__msgpack_chunked_array__"):
            shape = tuple(
                value["shape"][str(index)] for index in range(len(value["shape"]))
            )
            chunks = [
                value["chunks"][str(index)] for index in range(len(value["chunks"]))
            ]
            yield path, np.concatenate(chunks).reshape(shape)
        elif isinstance(value, dict):
            yield from arrays(value, path)
        else:
            yield path, value


def load_flax_weights(model, path, *, split_layer_indices=False, legacy_vae=False):
    source = msgpack.unpackb(path.read_bytes(), raw=False, ext_hook=read_array)
    expected = model.state_dict()
    state = {}
    for keys, value in arrays(source):
        parts = list(keys)
        if parts[-1] == "kernel":
            parts[-1] = "weight"
            value = value.transpose(3, 2, 0, 1) if value.ndim == 4 else value.T
        elif parts[-1] in {"scale", "embedding"}:
            parts[-1] = "weight"

        if split_layer_indices and "time_embedding" not in parts:
            parts = [re.sub(r"_(\d)", r".\1", part) for part in parts]
        name = ".".join(parts)
        if legacy_vae:
            for old, new in (
                ("query", "to_q"),
                ("key", "to_k"),
                ("value", "to_v"),
                ("proj_attn", "to_out.0"),
            ):
                renamed = name.replace(f".{old}.", f".{new}.")
                if renamed in expected:
                    name = renamed
        if name in state or name not in expected or expected[name].shape != value.shape:
            raise ValueError(f"Unexpected Flax tensor {name} with shape {value.shape}")
        state[name] = torch.from_numpy(
            np.array(value, dtype=np.float32, order="C", copy=True)
        )
    model.load_state_dict(state, strict=True, assign=True)
