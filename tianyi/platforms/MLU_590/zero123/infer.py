"""Generate a Zero-1-to-3 view on MLU590."""

import torch

from tianyi.models.zero123 import infer
from tianyi.platforms.MLU_590.precision import set_precision

DEFAULT_SEED = infer.DEFAULT_SEED
NOMINAL_DISTANCE = infer.NOMINAL_DISTANCE
generate_views = infer.generate_views


def load_model(seed):
    set_precision()
    torch.backends.cnnl.allow_tf32 = False
    return infer.load_model(seed, device="mlu:0")


if __name__ == "__main__":
    infer.main(loader=load_model)
