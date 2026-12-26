"""Generate 512×512 anime faces with GenForce StyleGAN on MLU590."""

from pathlib import Path

import torch

from tianyi.models.huggan_stylegan_animeface512 import infer
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    infer.main(
        Path(infer.__file__).with_name("config.json"),
        "mlu:0",
        torch.mlu.manual_seed_all,
    )
