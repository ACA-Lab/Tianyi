"""Score Klein illustration transfers with DINOv2 on Ascend 910B."""

import os

from evaluation.omni_consistency.evaluate import main, render
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein_illustration_style_transfer.infer import (
    load_pipeline,
)


def render_pairs(rows, dataset, output):
    with cpu_generator():
        render(rows, dataset, output, load=load_pipeline)


if __name__ == "__main__":
    os.environ["XFORMERS_DISABLED"] = "1"
    use_fp32()
    main(render_pairs, device="npu:0")
