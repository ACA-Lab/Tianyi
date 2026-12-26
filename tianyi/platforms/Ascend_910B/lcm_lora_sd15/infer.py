from functools import partial

from tianyi.models.lcm_img2img import edit
from tianyi.models.lcm_lora_sd15.infer import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sd15_edit import main

if __name__ == "__main__":
    with fp32_attention():
        main("lcm_lora_sd15", load_pipeline, partial(edit, size=512))
