"""Run the single-device Open-Sora v2 image and video stages on MLU590."""

import random
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401


def prepare_runtime():
    for package in (
        "transformer_engine",
        "xformers",
        "deepspeed",
        "bitsandbytes",
        "colossalai",
    ):
        sys.modules[package] = None


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)


def initialize():
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.mlu.set_device(0)
    dist.init_process_group(backend="gloo")
    # The single-rank ColossalAI launch reseeds both stages after reading the config.
    set_seed(1024)


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)).to(x.dtype)


if __name__ == "__main__":
    from tianyi.models.opensora_v2.infer import main

    main()
