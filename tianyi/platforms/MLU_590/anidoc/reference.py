"""Use PyTorch 2.6 for the CPU trajectory draw and FP16 function values."""

import os
import subprocess
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import sigmoid
from torch.nn import functional as F
from torch.nn.functional import gelu, silu


def run_reference(request=None):
    with TemporaryDirectory() as work:
        path = Path(work) / "result.pt"
        if request is not None:
            torch.save(request, path)
        env = {
            **os.environ,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "PYTHONPATH": "/opt/tianyi/cosmos-h-resize:/opt/tianyi/anidoc",
        }
        subprocess.run([sys.executable, "-S", __file__, path], env=env, check=True)
        return torch.load(path, weights_only=True)


def select_tracks(*inputs, **options):
    # CPU multinomial changed after Torch 2.6. Continue the author's RNG stream.
    state, tracks = run_reference((torch.get_rng_state(), inputs, options))
    torch.set_rng_state(state)
    return tracks


def activation_values():
    torch.backends.mkldnn.enabled = False
    bits = torch.arange(-32768, 32768, dtype=torch.int32)
    x = bits.short().view(torch.float16)
    return {"gelu": F.gelu(x), "silu": F.silu(x), "sigmoid": torch.sigmoid(x)}


@lru_cache(maxsize=1)
def tables():
    return {name: data.to("mlu") for name, data in run_reference().items()}


def lookup(name, x):
    # The signed 16-bit index covers every possible FP16 input, including -0.
    bits = x.view(torch.int16).reshape(-1).int() + 32768
    return tables()[name].index_select(0, bits).view(x.shape)


def mlu_half(x):
    return x.dtype == torch.float16 and x.device.type == "mlu"


def exact_gelu(input, *, approximate="none"):
    if mlu_half(input) and approximate == "none":
        return lookup("gelu", input)
    return gelu(input, approximate=approximate)


def exact_silu(input, inplace=False):
    if not mlu_half(input):
        return silu(input, inplace=inplace)
    output = lookup("silu", input)
    return input.copy_(output) if inplace else output


def exact_sigmoid(input, *, out=None):
    if mlu_half(input) and out is None:
        return lookup("sigmoid", input)
    return sigmoid(input, out=out)


@contextmanager
def use_denoising_activations():
    with (
        patch.object(F, "silu", exact_silu),
        patch.object(torch, "sigmoid", exact_sigmoid),
    ):
        yield


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.exists():
        from select_trajectory import sample_trajectories_with_ref

        state, inputs, options = torch.load(path, weights_only=True)
        torch.set_rng_state(state)
        result = sample_trajectories_with_ref(*inputs, **options)
        torch.save((torch.get_rng_state(), result), path)
    else:
        torch.save(activation_values(), path)
