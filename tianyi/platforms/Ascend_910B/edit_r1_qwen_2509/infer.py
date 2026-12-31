from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main("edit_r1_qwen_2509", edit_rgb, staged=True)
