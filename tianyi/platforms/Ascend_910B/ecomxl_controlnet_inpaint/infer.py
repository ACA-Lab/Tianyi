from tianyi.models.ecomxl_controlnet_inpaint.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.sdxl_edit import main

if __name__ == "__main__":
    main("ecomxl_controlnet_inpaint", load_pipeline, edit, draws=26)
