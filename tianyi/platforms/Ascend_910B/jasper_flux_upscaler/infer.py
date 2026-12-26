"""Upscale a portrait with the Jasper FLUX ControlNet."""

import torch

from tianyi.models.jasper_flux_upscaler import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux_controlnet import control_noise


def load_model():
    use_fp32()
    torch.set_num_threads(4)
    return infer.load_model(device="npu:0")


def upscale(pipe, low, *, seed, prompt=""):
    with control_noise():
        return infer.upscale(pipe, low, seed=seed, prompt=prompt, device="npu:0")


if __name__ == "__main__":
    infer.main(load_model, upscale)
