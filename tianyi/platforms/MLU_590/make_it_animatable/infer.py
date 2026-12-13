"""Predict 52 joint heads and tails from a triangle mesh on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.make_it_animatable.infer import load_model as load_pcae
from tianyi.models.make_it_animatable.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(seed):
    set_precision()
    torch.mlu.manual_seed_all(seed)
    torch.backends.cnnl.deterministic = True
    torch.backends.cnnl.benchmark = False
    return load_pcae(seed, device="mlu:0")


if __name__ == "__main__":
    main(load_model)
