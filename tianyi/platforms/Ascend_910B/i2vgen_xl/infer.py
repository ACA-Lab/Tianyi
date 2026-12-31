from functools import partial
from pathlib import Path

import torch
from diffusers import I2VGenXLPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.i2vgen_xl.infer import prepare_condition
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    with cpu_generator():
        run_cli(
            partial(load_pipeline, pipeline_class=I2VGenXLPipeline),
            Path(__file__).resolve().parents[3] / "models/i2vgen_xl/config.json",
            image_conditioned=True,
            prepare_condition=prepare_condition,
            device="npu:0",
        )
