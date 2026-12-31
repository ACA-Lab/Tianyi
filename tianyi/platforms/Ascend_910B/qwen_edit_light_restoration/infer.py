from tianyi.models.qwen_edit_light_restoration.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main(
            "qwen_edit_light_restoration",
            edit,
            staged=True,
            eager_rms=True,
            adapter_name="light_restoration",
        )
