"""Upscale a grayscale CT slice with the LIDC-normal checkpoint on MLU590."""

import sys

import torch
from torchvision.transforms import functional

from tianyi.models.medical_gensr_lidc_x4 import infer
from tianyi.models.sr_cli import main
from tianyi.platforms.MLU_590.precision import set_precision

upscale = infer.upscale


def load_model():
    # BasicSR 1.4.2 imports this function from the old torchvision module.
    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    torch.set_num_threads(4)
    set_precision()
    return infer.load_model(device=torch.device("mlu:0"))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
