"""Restore an image at 4× resolution with InvSR v5 on MLU590."""

from functools import partial

import torch
import torch_mlu  # noqa: F401

from tianyi.models.invsr.infer import load_model as load_invsr
from tianyi.models.invsr.infer import main
from tianyi.models.invsr.infer import upscale as restore_image

upscale = partial(restore_image, device="mlu:0")


def load_model(variant):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return load_invsr(variant)


if __name__ == "__main__":
    main(load=load_model, restore=upscale, variants=("v5",))
