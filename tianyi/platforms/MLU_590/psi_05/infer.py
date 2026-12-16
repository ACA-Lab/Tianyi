"""Predict five RGB frames from a reference image and a camera trajectory."""

import torch

from tianyi.models.psi_05.infer import main
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.psi_05.sampling import RGBSampling


def sample_rgb(seed):
    torch.mlu.manual_seed_all(seed)
    return RGBSampling(seed)


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", sampling_context=sample_rgb)
