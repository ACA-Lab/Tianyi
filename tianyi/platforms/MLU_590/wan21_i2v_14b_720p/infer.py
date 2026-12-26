"""Run Wan2.1 I2V 14B 720P Diffusers on MLU590."""

from pathlib import Path

import torch

from tianyi.models.wan_image_to_video import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(4)
    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(models / "wan21_i2v_14b_720p" / "config.json", __doc__, device="mlu:0")
