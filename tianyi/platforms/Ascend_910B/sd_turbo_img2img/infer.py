from functools import partial

from tianyi.models.diffusers_img2img import edit_resized, load_pipeline
from tianyi.platforms.Ascend_910B.sd15_edit import main

if __name__ == "__main__":
    main("sd_turbo_img2img", load_pipeline, partial(edit_resized, size=(512, 512)))
