"""Run NVIDIA Wan2.2 T2V A14B NVFP4 on Ascend 910B."""

from pathlib import Path

import torch

from tianyi.models.nvidia_wan22_t2v_a14b_nvfp4 import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with torch.inference_mode(), cpu_generator():
        run_cli(infer.load_pipeline, config, device="npu:0")
