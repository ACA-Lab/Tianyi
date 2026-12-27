from tianyi.models.qwen_edit_extract_outfit.infer import edit
from tianyi.models.qwen_edit_lora import EDIT_2511
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main(
            "qwen_edit_extract_outfit",
            edit,
            staged=True,
            eager_rms=True,
            base=EDIT_2511,
        )
