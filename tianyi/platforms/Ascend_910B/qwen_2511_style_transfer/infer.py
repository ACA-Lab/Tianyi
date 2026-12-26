from tianyi.models.qwen_edit_lora import EDIT_2511
from tianyi.models.qwen_edit_lora import edit_rgb_pair as edit
from tianyi.platforms.Ascend_910B.qwen_edit import main

if __name__ == "__main__":
    main(
        "qwen_2511_style_transfer",
        edit,
        image_count=2,
        staged=True,
        base=EDIT_2511,
        eager_rms=True,
    )
