"""Estimate a camera trajectory with Human3R on MLU590."""

import random

import numpy as np
import torch
import torch_mlu  # noqa: F401

from tianyi.models.human3r.infer import estimate_poses, main


def predict(frames):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.mlu.manual_seed_all(42)
    # CroCo enables TF32 for matrix multiplication when the model is imported.
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.cnnl.deterministic = True
    torch.backends.cnnl.benchmark = False
    return estimate_poses(frames, "mlu:0")


if __name__ == "__main__":
    main(predict)
