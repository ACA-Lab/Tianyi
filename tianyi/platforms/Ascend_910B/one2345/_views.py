"""Generate the eight principal and 32 auxiliary views with Zero123-XL."""

import os
import sys
from pathlib import Path

import torch
import torch_npu
from torch import nn

from tianyi.models.one2345.infer import generate_views
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def upcast_input(module, inputs):
    return (inputs[0].float(),)


def prepare_model(model, seed):
    model.rng = PhiloxNoise(seed)
    # CLIP and LDM cast their own normalization inputs to FP32.
    for layer in model.modules():
        if isinstance(layer, (nn.LayerNorm, nn.GroupNorm)):
            layer.float()
            if type(layer) in (nn.LayerNorm, nn.GroupNorm):
                layer.register_forward_pre_hook(upcast_input)


if __name__ == "__main__":
    image, output, seed, checkpoints = sys.argv[1:]
    torch_npu.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    os.environ.setdefault("U2NET_HOME", str(Path(torch.hub.get_dir()) / "u2net"))
    generate_views(
        Path(image),
        Path(output),
        int(seed),
        Path(checkpoints),
        device="npu:0",
        prepare_model=prepare_model,
    )
