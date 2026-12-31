"""Animate an image with the CogVideoX1.5 camera motion LoRA on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch
from diffusers import CogVideoXImageToVideoPipeline

from tianyi.models.cogvideox_camera_motion import infer
from tianyi.platforms.Ascend_910B.cogvideox import load_on_ascend
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    config = Path(infer.__file__).with_name("config.json")
    load = partial(load_on_ascend, pipeline_class=CogVideoXImageToVideoPipeline)
    with cpu_generator():
        infer.run_cli(load, config, device="npu:0", image_conditioned=True)
