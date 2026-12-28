from tianyi.models.qwen_edit_flat_log_color.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main("qwen_edit_flat_log_color", edit, staged=True, eager_rms=True)
