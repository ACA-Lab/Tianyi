"""Restore a portrait with ASASR's FLUX.1-dev adapters on MLU590."""

from functools import partial

import numpy as np
import torch

from tianyi.models.asasr import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return infer.build_pipeline().to("mlu:0")


def set_seed(seed):
    torch.manual_seed(seed)
    torch.mlu.manual_seed(seed)
    np.random.seed(seed)


upscale = partial(infer.upscale, set_seed=set_seed)

if __name__ == "__main__":
    infer.main(load_model, upscale)
