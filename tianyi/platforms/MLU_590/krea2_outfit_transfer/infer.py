"""Run Krea 2 Outfit Transfer on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    from tianyi.models.krea2_outfit_transfer.infer import main as transfer

    torch.mlu.set_device(0)
    set_precision()
    transfer(device="mlu:0")


if __name__ == "__main__":
    main()
