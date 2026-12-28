from diffusers import QwenImageEditPlusPipeline

from tianyi.platforms.Ascend_910B.nunchaku_qwen_image_edit.infer import main

if __name__ == "__main__":
    main("quantfunc_nunchaku_qwen_image_edit_2511", QwenImageEditPlusPipeline)
