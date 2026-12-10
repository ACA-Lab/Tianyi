"""Decompose an image into four RGBA layers with Qwen-Image-Layered on MLU590."""

import torch

from tianyi.models.qwen_image_layered.infer import main as decompose
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    torch.set_num_threads(8)
    set_precision()
    decompose(device="mlu:0")


if __name__ == "__main__":
    main()
