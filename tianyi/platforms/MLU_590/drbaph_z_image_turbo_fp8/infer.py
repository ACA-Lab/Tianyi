"""Generate images with drbaph Z-Image-Turbo FP8 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.platforms.MLU_590.z_image_fp8 import run

if __name__ == "__main__":
    run(Path(__file__).with_name("config.json"), __doc__)
