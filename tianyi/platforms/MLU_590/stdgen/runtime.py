"""Initialize each StdGEN subprocess before it constructs the model."""

import os
import random

import numpy as np
import torch

from tianyi.platforms.MLU_590.precision import set_precision


def configure_stage():
    set_precision()
    torch.mlu.set_device(0)
    seed = int(os.environ["STDGEN_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
