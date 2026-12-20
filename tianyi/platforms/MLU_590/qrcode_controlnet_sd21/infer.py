"""Render a QR bitmap with Stable Diffusion 2.1 and ControlNet on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch.nn.functional as F
import torch_mlu  # noqa: F401

from tianyi.models.image_to_image import run_cli
from tianyi.models.qrcode_controlnet_sd21 import infer

from .precision import align_layers, attention, velocity_step


def load_pipeline(config):
    pipe = infer.build_pipeline(config)
    align_layers(pipe)
    pipe.enable_model_cpu_offload(device="mlu:0")
    scheduler = pipe.scheduler
    stride = (
        scheduler.config.num_train_timesteps
        // config["sampling"]["num_inference_steps"]
    )
    scheduler.step = partial(
        velocity_step,
        scheduler.alphas_cumprod.cpu(),
        scheduler.final_alpha_cumprod.cpu(),
        stride,
    )
    return pipe


def generate(pipe, request, sampling):
    sdpa = partial(attention, F.scaled_dot_product_attention)
    with patch.object(F, "scaled_dot_product_attention", sdpa):
        infer.generate(pipe, request, sampling)


if __name__ == "__main__":
    config = Path(infer.__file__).with_name("config.json")
    run_cli(load_pipeline, generate, config, __doc__)
