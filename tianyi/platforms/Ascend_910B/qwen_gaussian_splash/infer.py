from tianyi.models.qwen_gaussian_splash.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import main

if __name__ == "__main__":
    main("qwen_gaussian_splash", edit, image_count=2, staged=True, lightning=True)
