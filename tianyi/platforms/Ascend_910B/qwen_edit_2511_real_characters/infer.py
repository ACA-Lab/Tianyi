"""Apply Anything to Real Characters on Ascend 910B."""

from tianyi.models.qwen_edit_2511_real_characters.infer import edit
from tianyi.models.qwen_edit_lora import EDIT_2511
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main(
            "qwen_edit_2511_real_characters",
            edit,
            base=EDIT_2511,
            staged=True,
            eager_rms=True,
        )
