from tianyi.models.qwen_edit_lora import EDIT
from tianyi.models.qwen_face_to_portrait.infer import edit
from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise(original=True):
        main("qwen_face_to_portrait", edit, staged=True, eager_rms=True, base=EDIT)
