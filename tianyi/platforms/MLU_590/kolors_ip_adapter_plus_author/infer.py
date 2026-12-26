"""Run Kolors IP-Adapter Plus on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    from tianyi.models.kolors_ip_adapter_plus_author.infer import main as ip_adapter

    torch.mlu.set_device(0)
    set_precision()
    ip_adapter(device="mlu:0")


if __name__ == "__main__":
    main()
