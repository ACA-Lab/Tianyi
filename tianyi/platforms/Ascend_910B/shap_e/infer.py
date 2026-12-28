"""Render Shap-E turntable views on one Ascend 910B."""

import torch

from tianyi.models.shap_e import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_numpy_noise


def initial_noise(seed, device):
    return sfu_numpy_noise(seed, (1, 1024 * 1024)).half().to(device)


def configure():
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})


if __name__ == "__main__":
    configure()
    infer.main(device="npu:0", initial_noise=initial_noise)
