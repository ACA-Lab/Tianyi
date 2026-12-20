"""Reconstruct one person from a set of reference views on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["deepspeed"] = None
    set_precision(convolution_tf32=False)
    torch.mlu.set_device(0)

    from tianyi.models.up2you.infer import main as reconstruct

    reconstruct(device="mlu:0")


if __name__ == "__main__":
    main()
