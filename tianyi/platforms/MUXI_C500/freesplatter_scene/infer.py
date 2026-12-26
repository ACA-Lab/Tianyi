"""Estimate the relative camera poses of two images on MetaX C500."""

import torch

from tianyi.models.freesplatter_scene.infer import main


def configure_convolution():
    # Keep the patch embedding convolution in FP32 on C500.
    torch.backends.cudnn.allow_tf32 = False


if __name__ == "__main__":
    configure_convolution()
    main()
