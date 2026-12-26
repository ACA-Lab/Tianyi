from tianyi.models.qwen_edit_lora import edit_rgb_pair as edit
from tianyi.platforms.Ascend_910B.qwen_edit import main

if __name__ == "__main__":
    main("qwen_multi_angle_lighting", edit, image_count=2, staged=True)
