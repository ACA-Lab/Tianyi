from tianyi.models.full_frame_inpainting import edit_full_frame, load_sd_inpaint_fp16
from tianyi.platforms.Ascend_910B.sd15_edit import main

if __name__ == "__main__":
    main("sd15_inpainting", load_sd_inpaint_fp16, edit_full_frame)
