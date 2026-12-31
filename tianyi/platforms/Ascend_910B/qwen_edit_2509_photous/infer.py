from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import run_sequential

if __name__ == "__main__":
    run_sequential("qwen_edit_2509_photous", edit_rgb, eager_rms=True)
