"""Export A100 rounding tables for SkyReels V1 without loading model weights."""

import math
from pathlib import Path
from runpy import run_module

import torch

if __name__ == "__main__":
    run_module(
        "tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig", run_name="__main__"
    )
    run_module("tianyi.platforms.MUXI_C500.f_lite.capture", run_name="__main__")
    positions = torch.arange(128, dtype=torch.float32, device="cuda")
    frequencies = torch.exp(-math.log(10000) * positions / 128)
    frequencies.cpu().numpy().tofile(Path("/outputs/skyreels-frequencies.f32"))
