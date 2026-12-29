"""Load the local DINOv2 source and run image-conditioned TRELLIS on Ascend."""

import os

import torch

from tianyi.models.trellis_image_large import infer


def reconstruct(images, output, seed, steps, *, config):
    os.environ["TRELLIS_DINO_SOURCE"] = "/opt/tianyi/mapanything/dinov2"
    os.environ["XFORMERS_DISABLED"] = "1"
    torch.npu.set_device(0)
    infer.reconstruct(images, output, seed, steps, config=config, device="npu")
