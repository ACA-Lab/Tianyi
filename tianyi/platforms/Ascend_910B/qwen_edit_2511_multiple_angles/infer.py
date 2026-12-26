from tianyi.models.qwen_edit_2511_multiple_angles.infer import edit
from tianyi.models.qwen_edit_lora import EDIT_2511
from tianyi.platforms.Ascend_910B.qwen_edit import main

if __name__ == "__main__":
    main("qwen_edit_2511_multiple_angles", edit, staged=True, base=EDIT_2511)
