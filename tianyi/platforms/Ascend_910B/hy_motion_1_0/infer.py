"""Run HY-Motion with the wooden mesh and real-valued rotary tables on Ascend."""

import os

import torch
import torch_npu  # noqa: F401


def configure_device():
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False


def load_model():
    from hymotion.network.positional_encoding import RotaryEmbedding

    from tianyi.models.hy_motion_1_0.infer import load_model as load_motion

    configure_device()
    # The upstream loader resolves the mannequin and motion statistics relative to its root.
    directory = os.getcwd()
    try:
        os.chdir("/opt/tianyi/hy-motion")
        model = load_motion("npu:0")
    finally:
        os.chdir(directory)
    for layer in model.modules():
        if isinstance(layer, RotaryEmbedding):
            layer.freqs_cis = tuple(table.to("npu:0") for table in layer.freqs_cis)
    return model


if __name__ == "__main__":
    from tianyi.models.hy_motion_1_0.infer import main

    main(load_pipeline=load_model)
