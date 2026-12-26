"""Restore Terra's Flax checkpoint and map its convolution kernels to OIHW."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from orbax import checkpoint as ocp

CHECKPOINT = "terra_4m_flax_orbax"


def restore_params(archive):
    with TemporaryDirectory(prefix="terra-") as directory:
        with ZipFile(archive) as source:
            source.extractall(directory)
        return ocp.PyTreeCheckpointer().restore(str(Path(directory) / CHECKPOINT))[
            "params"
        ]


def add_conv(state, name, source):
    state[f"{name}.weight"] = np.asarray(source["kernel"]).transpose(3, 2, 0, 1)
    state[f"{name}.bias"] = np.asarray(source["bias"])


def add_residual(state, name, source):
    has_shortcut = "Conv_2" in source
    if has_shortcut:
        add_conv(state, f"{name}.shortcut", source["Conv_0"])
    add_conv(state, f"{name}.conv1", source[f"Conv_{int(has_shortcut)}"])
    add_conv(state, f"{name}.conv2", source[f"Conv_{1 + int(has_shortcut)}"])
    norm = source["GroupNorm_0"]
    state[f"{name}.norm.weight"] = np.asarray(norm["scale"])
    state[f"{name}.norm.bias"] = np.asarray(norm["bias"])


def map_params(params, config):
    state = {}
    levels = len(config["num_features"]) - 1
    depth = config["block_depth"]
    for index in range(levels):
        for name, kind in (("down_blocks", "DownBlock"), ("up_blocks", "UpBlock")):
            block = params[f"{kind}_{index}"]
            for layer in range(depth):
                add_residual(
                    state,
                    f"{name}.{index}.res_blocks.{layer}",
                    block[f"ResidualBlock_{layer}"],
                )
    for layer in range(depth):
        add_residual(state, f"mid_blocks.{layer}", params[f"ResidualBlock_{layer}"])
    add_conv(state, "final_conv", params["Conv_0"])
    return state
