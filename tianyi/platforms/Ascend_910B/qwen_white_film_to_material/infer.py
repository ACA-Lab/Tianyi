from tianyi.models.qwen_edit_lora import EDIT
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise(original=True):
        main(
            "qwen_white_film_to_material",
            lightning=True,
            staged=True,
            eager_rms=True,
            base=EDIT,
            adapter_name="white_to_material",
        )
