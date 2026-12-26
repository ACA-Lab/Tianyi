"""Generate CIFAR-10 images with Energy Matching on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.energy_matching_cifar10.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    main(device="mlu:0")
