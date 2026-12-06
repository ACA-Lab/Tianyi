"""Generate CIFAR-10 images with R3GAN on MLU590."""

from pathlib import Path

import torch
import torch_mlu

from tianyi.models.r3gan import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch_mlu.backends.cnnl.set_flags(_allow_tf32=True, _fp32_precision=None)
    torch_mlu.backends.mlu.custom.allow_tf32 = False
    model = Path(__file__).resolve().parents[3] / "models" / "r3gan_cifar10"
    main(model / "config.json", device="mlu:0")
