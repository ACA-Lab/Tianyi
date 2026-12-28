"""Restore videos with SwiftVR on one Ascend 910B."""

import torch
import torch_npu  # noqa: F401

from tianyi.models.swiftvr.infer import main

if __name__ == "__main__":
    torch.npu.set_device(0)
    with torch.inference_mode():
        main(device="npu:0")
