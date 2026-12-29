"""Reconstruct a mesh from one image with Hunyuan3D-2mini Turbo on Ascend."""

from tianyi.models.hunyuan3d_2mini_turbo import infer
from tianyi.platforms.Ascend_910B.hunyuan_shape import npu_pipeline


def reconstruct(images, output):
    with npu_pipeline():
        infer.reconstruct(images, output)


if __name__ == "__main__":
    with npu_pipeline():
        infer.main()
