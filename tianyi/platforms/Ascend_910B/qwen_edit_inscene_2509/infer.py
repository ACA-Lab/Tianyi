from tianyi.models.qwen_edit_inscene_2509.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import main

if __name__ == "__main__":
    main("qwen_edit_inscene_2509", edit, staged=True, eager_rms=True)
