from functools import partial

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.sdxl_inpainting_0_1.infer import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl_edit import main

if __name__ == "__main__":
    with fp32_attention():
        main(
            "sdxl_inpainting_0_1",
            load_pipeline,
            partial(edit_full_frame, size=1024),
            draws=3,
        )
