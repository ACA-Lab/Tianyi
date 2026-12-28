from functools import partial

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.realvisxl_v4_inpainting.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl_edit import main

if __name__ == "__main__":
    main(
        "realvisxl_v4_inpainting",
        load_pipeline,
        partial(edit_full_frame, size=768),
        draws=3,
    )
