"""Generate 1024-pixel RGB images with NVIDIA PixelDiT on MLU590."""

import warnings

import torch
import torch_mlu  # noqa: F401

from tianyi.models.pixeldit_1300m_1024.infer import main as generate


def main():
    warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")
    torch.set_num_threads(8)
    generate(device="mlu:0")


if __name__ == "__main__":
    main()
