"""Generate images with the original Qwen-Image checkpoint."""

from functools import partial
from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_qwenimage
from diffusers.pipelines.qwenimage import pipeline_qwenimage
from huggingface_hub import snapshot_download

from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.qwen_edit import rotate
from tianyi.platforms.Ascend_910B.qwen_image import StagedPipeline, main


def load_pipeline(config):
    source = snapshot_download(**config["checkpoint"])
    config["sampling"]["generator_device"] = "cpu"
    return StagedPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(pipeline_qwenimage, "randn_tensor", draw_noise),
        patch.dict(
            transformer_qwenimage.ROPE_PER_DEVICE, npu=partial(rotate, use_real=False)
        ),
    ):
        main("qwen_image", load_pipeline)
