from functools import partial
from unittest.mock import patch

import torch
from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit

from tianyi.models.runware_qwen_image_edit.infer import build_pipeline, edit
from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.qwen_edit import StagedOriginalPipeline, run_staged

if __name__ == "__main__":
    torch.set_num_threads(4)
    with patch.object(pipeline_qwenimage_edit, "randn_tensor", draw_noise):
        run_staged(
            "runware_qwen_image_edit",
            partial(build_pipeline, pipeline_class=StagedOriginalPipeline),
            partial(edit, generator_device="cpu"),
        )
