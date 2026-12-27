"""Reconstruct an object from its front view with PartCrafter on Ascend 910B."""

from unittest.mock import patch

from src.pipelines import pipeline_partcrafter

from tianyi.models.partcrafter import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def reconstruct(images, output):
    use_fp32()
    with patch.object(pipeline_partcrafter, "randn_tensor", sfu_noise):
        infer.reconstruct(images, output, device="npu:0")


if __name__ == "__main__":
    infer.main(reconstruct)
