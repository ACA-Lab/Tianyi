from functools import partial

from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb_pair
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main(
            "qwen_monochrome_charachange",
            partial(edit_rgb_pair, size=(512, 512)),
            staged=True,
            eager_rms=True,
            base=EDIT_2511,
            image_count=2,
        )
