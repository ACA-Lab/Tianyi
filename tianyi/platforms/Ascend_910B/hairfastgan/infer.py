"""Transfer hair shape and color with HairFastGAN on Ascend 910B."""

from functools import partial
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from tianyi.models.hairfastgan import infer


def main():
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = True
    # The pinned encoders include legacy objects and CUDA storage locations.
    load = partial(torch.load, map_location="cpu", weights_only=False)
    with patch.object(torch, "load", load):
        infer.main(device="npu:0")


if __name__ == "__main__":
    main()
