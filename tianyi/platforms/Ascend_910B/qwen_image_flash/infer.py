from functools import partial
from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_qwenimage
from diffusers.pipelines.qwenimage import pipeline_qwenimage

from tianyi.models.comfy_video import text_requests
from tianyi.models.qwen_image_flash.infer import create_pipeline
from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.qwen_edit import rotate, run_staged
from tianyi.platforms.Ascend_910B.qwen_image import StagedPipeline, render


def generate(pipe, request, sampling):
    render(pipe, request, {**sampling, "generator_device": "cpu"})


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(pipeline_qwenimage, "randn_tensor", draw_noise),
        patch.dict(
            transformer_qwenimage.ROPE_PER_DEVICE, npu=partial(rotate, use_real=False)
        ),
    ):
        run_staged(
            "qwen_image_flash",
            partial(create_pipeline, pipeline_class=StagedPipeline),
            generate,
            requests=text_requests("Generate images with Qwen-Image-Flash."),
        )
