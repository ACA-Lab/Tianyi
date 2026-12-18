"""Animate a human or animal portrait with JoyVASA on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.joyvasa import landmarks
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules["onnxruntime"] = landmarks
    from tianyi.models.joyvasa.infer import main

    set_precision()
    main(seed_all=torch.mlu.manual_seed_all)
