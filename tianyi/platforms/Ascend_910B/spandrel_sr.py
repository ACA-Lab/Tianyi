"""Run the raw 4× Spandrel network in FP32."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models import spandrel_sr
from tianyi.platforms.Ascend_910B.device import use_fp32

upscale = partial(spandrel_sr.upscale, device="npu:0")


def load(name):
    use_fp32()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config = Path(spandrel_sr.__file__).parent / name / "config.json"
    return spandrel_sr.load(config, raw_network=True, device="npu:0")
