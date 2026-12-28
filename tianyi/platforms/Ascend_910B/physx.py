"""Load the PhysX vision-language model on one Ascend 910B."""

import os

import torch

from tianyi.models import physx
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_vlm(checkpoint, processor):
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    os.environ["XFORMERS_DISABLED"] = "1"
    return physx.load_vlm(
        checkpoint, processor, device_map={"": "npu:0"}, use_fast=False
    )
