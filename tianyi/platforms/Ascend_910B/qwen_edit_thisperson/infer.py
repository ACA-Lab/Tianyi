from functools import partial

from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import run_sequential

if __name__ == "__main__":
    edit = partial(edit_rgb, size=(512, 512))
    run_sequential("qwen_edit_thisperson", edit, eager_rms=True)
