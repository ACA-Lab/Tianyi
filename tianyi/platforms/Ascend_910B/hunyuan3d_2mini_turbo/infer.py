"""Reconstruct a mesh from one image with Hunyuan3D-2mini Turbo on Ascend."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

from tianyi.models.hunyuan3d_2mini_turbo import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


@contextmanager
def npu_pipeline():
    use_fp32()
    pipeline = infer.Hunyuan3DDiTFlowMatchingPipeline
    load = partial(pipeline.from_pretrained, device="npu:0")
    with cpu_generator(), patch.object(pipeline, "from_pretrained", load):
        yield


def reconstruct(images, output):
    with npu_pipeline():
        infer.reconstruct(images, output)


if __name__ == "__main__":
    with npu_pipeline():
        infer.main()
