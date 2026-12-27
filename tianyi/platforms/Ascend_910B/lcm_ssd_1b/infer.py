from functools import partial

from tianyi.models.lcm_img2img import edit
from tianyi.models.lcm_ssd_1b.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl_edit import main

if __name__ == "__main__":
    main("lcm_ssd_1b", load_pipeline, partial(edit, size=1024), draws=3)
