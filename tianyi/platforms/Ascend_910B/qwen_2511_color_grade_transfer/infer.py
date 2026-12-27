from functools import partial
from unittest.mock import patch

import torch
from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus

from tianyi.models.qwen_2511_color_grade_transfer.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.qwen_edit import StagedEditPipeline, run_staged

if __name__ == "__main__":
    torch.set_num_threads(4)
    loader = partial(load_pipeline, pipeline=StagedEditPipeline, offload=False)
    with patch.object(pipeline_qwenimage_edit_plus, "randn_tensor", draw_noise):
        run_staged(
            "qwen_2511_color_grade_transfer",
            loader,
            partial(edit, generator_device="cpu"),
            image_count=2,
        )
