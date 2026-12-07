"""Run SLAM3R Image-to-Points on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.slam3r_i2p.infer import infer_scene as predict
from tianyi.models.slam3r_i2p.infer import run


def infer_scene(paths):
    torch.backends.mlu.matmul.allow_tf32 = True
    return predict(paths, device="mlu:0")


if __name__ == "__main__":
    run(infer_scene, __doc__)
