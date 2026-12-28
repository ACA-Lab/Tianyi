from functools import partial

from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main(
            "qwen_edit_apply_texture",
            partial(edit_rgb, image_list=True),
            staged=True,
            eager_rms=True,
        )
