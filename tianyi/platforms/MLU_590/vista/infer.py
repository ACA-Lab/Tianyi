"""Predict future driving frames with Vista on one MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, transformer_engine=None)
    torch.mlu.set_device(0)
    set_precision()
    from tianyi.models.vista.infer import main

    main()
