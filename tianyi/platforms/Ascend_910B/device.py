import torch
import torch_npu  # noqa: F401


def use_fp32():
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
