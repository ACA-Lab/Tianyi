"""Reconstruct a mesh from three views with Hunyuan3D-2mv on Ascend."""

from tianyi.models.hunyuan3d_2mv import infer
from tianyi.platforms.Ascend_910B.hunyuan_shape import npu_pipeline


def reconstruct(images, output):
    with npu_pipeline():
        infer.reconstruct(images, output)


if __name__ == "__main__":
    with npu_pipeline():
        infer.main()
