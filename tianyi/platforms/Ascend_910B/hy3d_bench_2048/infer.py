"""Generate a mesh with the 2,048-token HY3D-Bench baseline."""

import torch
from baselines.core.pipelines import Hunyuan3DDiTFlowMatchingPipeline

from tianyi.models.hy3d_bench_2048 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.hunyuan_shape import ShapePipelineMixin


class ShapePipeline(ShapePipelineMixin, Hunyuan3DDiTFlowMatchingPipeline):
    """Use the baseline's FP16 latents drawn from the global seed."""


def reconstruct(images, output):
    use_fp32()
    infer.reconstruct(
        images,
        output,
        "tianyi.platforms.Ascend_910B.hy3d_bench_2048.infer.ShapePipeline",
        seed_device=torch.npu,
    )


if __name__ == "__main__":
    infer.main(reconstruct)
