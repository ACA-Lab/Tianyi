from functools import partial
from unittest.mock import patch

from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus

from tianyi.models.qwen_edit_chibi_style.infer import edit
from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.qwen_edit import main

if __name__ == "__main__":
    with patch.object(pipeline_qwenimage_edit_plus, "randn_tensor", draw_noise):
        main(
            "qwen_edit_chibi_style",
            partial(edit, generator_device="cpu"),
            staged=True,
            eager_rms=True,
        )
