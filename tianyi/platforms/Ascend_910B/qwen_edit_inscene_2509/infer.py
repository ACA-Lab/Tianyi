from tianyi.models.qwen_edit_inscene_2509.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main("qwen_edit_inscene_2509", edit, staged=True, eager_rms=True)
