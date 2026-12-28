"""Run JoyAI Image Edit with single-card CPU offload."""

from functools import partial
from pathlib import Path

import torch
from diffusers.pipelines.joyimage import pipeline_joyimage_edit

from tianyi.models.image_to_image import run_cli
from tianyi.models.joyai_image_edit import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_numpy_noise


def initial_noise(shape, *, generator, device, dtype):
    return sfu_numpy_noise(generator.initial_seed(), shape).to(
        device=device, dtype=dtype
    )


def load_pipeline(config):
    # The VAE samples its posterior with the default generator in a separate module.
    pipeline_joyimage_edit.randn_tensor = initial_noise
    pipe = pipeline_joyimage_edit.JoyImageEditPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"]
    )
    pipe.to(torch.bfloat16)
    pipe.enable_model_cpu_offload(gpu_id=0, device="npu")
    return pipe


if __name__ == "__main__":
    use_fp32()
    run_cli(
        load_pipeline,
        partial(infer.edit, generator_device="cpu"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
