from functools import partial

from tianyi.models.dreamshaper_8_inpainting.infer import load_pipeline
from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.platforms.Ascend_910B.sd15_edit import main

if __name__ == "__main__":
    main("dreamshaper_8_inpainting", load_pipeline, partial(edit_full_frame, size=512))
