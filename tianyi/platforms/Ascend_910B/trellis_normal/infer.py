"""Reconstruct a mesh from an RGBA normal map with TRELLIS Normal on Ascend 910B."""

import os

import torch

from tianyi.models.trellis_image_large import infer
from tianyi.models.trellis_normal.infer import CONFIG, STEPS


def reconstruct(images, output, seed=42, steps=STEPS, *, config=CONFIG):
    os.environ["TRELLIS_DINO_SOURCE"] = "/opt/tianyi/mapanything/dinov2"
    os.environ["XFORMERS_DISABLED"] = "1"
    torch.npu.set_device(0)
    infer.reconstruct(images, output, seed, steps, config=config, device="npu")


if __name__ == "__main__":
    infer.main(CONFIG, __doc__, default_steps=STEPS, reconstruct_fn=reconstruct)
