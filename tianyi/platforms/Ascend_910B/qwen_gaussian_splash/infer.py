from tianyi.models.qwen_gaussian_splash.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main(
            "qwen_gaussian_splash",
            edit,
            image_count=2,
            staged=True,
            lightning=True,
            eager_rms=True,
        )
