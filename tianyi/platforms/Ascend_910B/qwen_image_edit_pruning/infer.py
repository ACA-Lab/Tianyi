from functools import partial
from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_qwenimage

from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import (
    StagedOriginalPipeline,
    edit_noise,
    rotate,
    run_staged,
)


def load_pipeline(config):
    torch.set_num_threads(4)
    return StagedOriginalPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )


if __name__ == "__main__":
    with (
        edit_noise(original=True),
        patch.dict(
            transformer_qwenimage.ROPE_PER_DEVICE, npu=partial(rotate, use_real=False)
        ),
    ):
        run_staged("qwen_image_edit_pruning", load_pipeline, edit_rgb)
