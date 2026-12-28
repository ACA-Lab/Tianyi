"""Render Shap-E turntable views on one Ascend 910B."""

import numpy as np
import torch
from _imm_normal import normal, radius

from tianyi.models.shap_e import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_words


def normal_pair(x, y):
    turn = np.float32(2 * np.pi * 2**-32)
    angle = ((y.astype(np.float32).astype(np.float64) + 0.5) * float(turn)).astype(
        np.float32
    )
    return normal(x, y), radius(x) * np.cos(angle)


def initial_noise(seed, device):
    # Four normals per A100 thread leave a partial second block for Shap-E.
    lanes = 108 * 2048
    x, y, z, w = philox_words(seed, np.arange(lanes), 0)
    tail = 1024 * 1024 - 4 * lanes
    a, b, _, _ = philox_words(seed, np.arange(tail), 1)
    values = np.concatenate((*normal_pair(x, y), *normal_pair(z, w), normal(a, b)))
    return torch.from_numpy(values.astype(np.float16)).view(1, -1).to(device)


def configure():
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})


if __name__ == "__main__":
    configure()
    infer.main(device="npu:0", initial_noise=initial_noise)
