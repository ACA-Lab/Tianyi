"""Reconstruct a mesh from an image and normalized box extents on Ascend."""

from unittest.mock import patch

from hy3dshape.pipelines import pipeline_generation_sit_omni

from tianyi.models.hunyuan3d_omni import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def _on_npu(run, *args):
    use_fp32()
    with patch.object(pipeline_generation_sit_omni, "randn_tensor", draw_noise):
        run(*args, device="npu:0")


def reconstruct(image, bbox, output, seed=42):
    _on_npu(infer.reconstruct, image, bbox, output, seed)


if __name__ == "__main__":
    _on_npu(infer.main)
