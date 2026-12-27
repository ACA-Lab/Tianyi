"""Reconstruct an object from its front view with TripoSG on Ascend 910B."""

from unittest.mock import patch

from triposg.pipelines import pipeline_triposg

from tianyi.models.triposg import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def reconstruct(images, output):
    use_fp32()
    with patch.object(pipeline_triposg, "randn_tensor", sfu_noise):
        infer.reconstruct(images, output, device="npu:0")


if __name__ == "__main__":
    infer.main(reconstruct)
