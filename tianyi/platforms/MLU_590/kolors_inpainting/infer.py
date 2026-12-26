"""Run Kolors background inpainting on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    from tianyi.models.kolors_inpainting.infer import main as inpaint

    torch.mlu.set_device(0)
    set_precision()
    inpaint(device="mlu:0")


if __name__ == "__main__":
    main()
